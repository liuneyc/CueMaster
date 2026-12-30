"""Qwen shot selection and coaching grounded in local Pooltool results."""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import cache, lru_cache
from hashlib import sha256
import json
from random import Random
import re
from threading import Lock
from time import monotonic
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .physics import (
    LENGTH, WIDTH, RADIUS, POCKETS, MIN_STROKE_SPEED, MAX_STROKE_SPEED,
    Layout, Outcome, RailSide, serialize_layout,
)
from .planner import (
    OFFSETS, SPEEDS, SPINS, WINS, analyze, analyzed_shots, coach_attack_rank,
    coach_attacks, describe, legal_rail_escape, next_shot, one_rail_escape,
    position_ready, route_tiers, score, stroke_key, trial,
)

Strategy = Literal["ai", "auto", "greedy", "position", "safety", "combination", "bank"]
STRATEGY_NAMES = {
    "greedy": "当前进球优先",
    "position": "兼顾下一杆",
    "safety": "防守",
    "combination": "传球",
    "bank": "翻袋",
    "steadyAttack": "稳定进攻",
}
POCKET_NAMES = dict(lb="左上角袋", lc="上方中袋", lt="右上角袋",
                    rb="左下角袋", rc="下方中袋", rt="右下角袋")
RAIL_NAMES: dict[RailSide, str] = {"left": "左库", "right": "右库", "top": "上库", "bottom": "下库"}
RAIL_WORDS: dict[str, RailSide] = {"左": "left", "右": "right", "上": "top", "下": "bottom"}
RAIL_REQUEST = re.compile(r"([左右上下])(?:手边|侧|边|方)?的?(?:先(?:碰|走))?\s*(?:(?:一|1)\s*)?库")
CONTEXT_TTL = 30 * 60
CONTEXT_LIMIT = 128
COACH_REPLY_TOKEN_LIMIT = 12_800
MODEL_REQUEST_TIMEOUT = 60


class ModelUnavailable(Exception):
    def __init__(self, reason: str = "upstream"):
        super().__init__(reason)
        self.reason = reason


def parse_completion(choice: dict, *, allow_text: bool) -> dict:
    content = choice["message"]["content"]
    if isinstance(content, list):
        content = "\n".join(
            part["text"] for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "output_text")
            and isinstance(part.get("text"), str)
        )
    if content is None:
        content = ""
    content = content.strip()
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1].strip()

    fence = re.fullmatch(r"```(?:json|text)?\s*\n(.*?)\n?```", content, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        content = fence[1].strip()

    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, dict):
        return value
    if choice.get("finish_reason") in ("length", "max_tokens"):
        raise ModelUnavailable("truncated")
    if allow_text:
        if isinstance(value, str) and value.strip():
            return {"reply": value.strip()}
        if content and not content.startswith(("{", "[", '"', "```", "<think")):
            return {"reply": content}
    raise ModelUnavailable("invalid_response")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


urlopen = build_opener(NoRedirect()).open


@dataclass(frozen=True)
class CoachModel:
    url: str
    name: str
    api_key: str = field(repr=False)
    revision: str = ""

    def complete(
        self, system: str, payload: dict, max_tokens: int, *,
        timeout: float = MODEL_REQUEST_TIMEOUT, history: list[dict[str, str]] | None = None,
    ) -> dict:
        messages = [{"role": "system", "content": system}]
        if history is None:
            content = json.dumps(payload, ensure_ascii=False)
        else:
            if history and history[0]["role"] == "assistant":
                messages.append({"role": "user", "content": "请先讲讲这一杆怎么打。"})
            for turn in history:
                if messages[-1]["role"] == turn["role"]:
                    messages[-1]["content"] += "\n" + turn["content"]
                else:
                    messages.append(dict(turn))
            evidence = {name: value for name, value in payload.items() if name != "question"}
            content = payload["question"] + "\n\n本杆球桌资料（仅供参考）：\n" + json.dumps(evidence, ensure_ascii=False)
        if messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n" + content
        else:
            messages.append({"role": "user", "content": content})
        request = Request(
            self.url,
            data=json.dumps({
                "model": self.name,
                "messages": messages,
                "temperature": 0,
                "max_tokens": max_tokens,
            }, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.api_key:
            request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urlopen(request, timeout=timeout) as response:
                completion = json.loads(response.read(256 * 1024))
            return parse_completion(completion["choices"][0], allow_text=history is not None)
        except HTTPError as error:
            reason = {401: "auth", 403: "auth", 429: "limited"}.get(error.code, "upstream")
            error.close()
            raise ModelUnavailable(reason) from None
        except TimeoutError:
            raise ModelUnavailable("timeout") from None
        except URLError as error:
            reason = "timeout" if isinstance(error.reason, TimeoutError) else "unreachable"
            raise ModelUnavailable(reason) from None
        except OSError:
            raise ModelUnavailable("unreachable") from None
        except (ValueError, AttributeError, TypeError, KeyError, IndexError):
            raise ModelUnavailable("invalid_response") from None


@dataclass(frozen=True)
class RailCheck:
    side: RailSide
    shot: dict | None = None


@dataclass(frozen=True)
class CoachContext:
    layout: Layout
    source: Literal["ai", "rule"]
    strategy: str
    selected: dict
    alternatives: dict
    comparison: dict | None = None
    model_revision: str = ""
    attack_idea: dict | None = None
    rail_check: RailCheck | None = None

    @property
    def comparison_shot(self) -> dict:
        return (self.rail_check.shot if self.rail_check else None) or self.selected


_contexts: OrderedDict[str, tuple[float, CoachContext]] = OrderedDict()
_context_lock = Lock()


def save_context(context: CoachContext) -> str:
    identifier = uuid4().hex
    with _context_lock:
        now = monotonic()
        while _contexts and (
            len(_contexts) >= CONTEXT_LIMIT or next(iter(_contexts.values()))[0] <= now
        ):
            _contexts.popitem(last=False)
        _contexts[identifier] = (now + CONTEXT_TTL, context)
    return identifier


def get_context(identifier: str) -> CoachContext:
    with _context_lock:
        item = _contexts.get(identifier)
        if item and item[0] > monotonic():
            return item[1]
        _contexts.pop(identifier, None)
    raise HTTPException(410, "这杆的教练会话已过期，请重新打开。")


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tipY: float | None = Field(None, ge=-0.75, le=0.75, strict=True)
    speed: float | None = Field(None, ge=MIN_STROKE_SPEED, le=MAX_STROKE_SPEED, strict=True)
    cueRail: RailSide | None = None

    @model_validator(mode="after")
    def single_parameter(self):
        if sum(value is not None for value in (self.tipY, self.speed, self.cueRail)) != 1:
            raise ValueError("每次试打请选择库边、击点或力度中的一项")
        return self


class CoachMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1200)


class ChatRequest(BaseModel):
    contextId: str = Field(min_length=32, max_length=32)
    message: str = Field("", max_length=500)
    history: list[CoachMessage] = Field(default_factory=list, max_length=12)
    change: Change | None = None


def candidates_for(layout: Layout) -> dict:
    chosen, remaining = [], []
    for routes, quota in zip(route_tiers(layout), (3, 2, 1)):
        tier = sorted(routes, key=lambda route: route.difficulty)
        chosen.extend(tier[:quota])
        remaining.extend(tier[quota:])
    chosen.extend(sorted(remaining, key=lambda route: route.difficulty)[:6 - len(chosen)])
    actions = [
        (replace(route, angle=round(route.angle % 360, 8) % 360), speed, spin)
        for route in chosen
        for speed in SPEEDS
        for spin in SPINS
    ]
    # Candidate IDs stay stable for this layout but do not encode the ranking.
    Random(int.from_bytes(sha256(repr(layout).encode()).digest())).shuffle(actions)
    return {f"C{i:03}": action for i, action in enumerate(actions)}


@lru_cache(maxsize=48)
def verified_coach_options(layout: Layout) -> tuple[dict, ...]:
    rules, rule_attacks, verified = analyzed_shots(layout)
    attacks = list(rule_attacks)
    seen = set(verified)

    @cache
    def sample(angle, speed, spin):
        return trial(layout, angle, speed, spin)

    def rollout(_layout, angle, speed, spin):
        return sample(*stroke_key(angle, speed, spin))

    for route, speed, spin in candidates_for(layout).values():
        key = stroke_key(route.angle, speed, spin)
        if key in seen:
            continue
        nominal = score(layout, route, speed, spin, rollout=rollout)
        options = [nominal] if nominal else []
        if nominal is None:
            for offset in OFFSETS:
                if offset == 0:
                    continue
                angle, _, _ = stroke_key(route.angle + offset, speed, spin)
                if (angle, speed, spin) not in seen:
                    options.append(score(
                        layout, replace(route, angle=angle), speed, spin, rollout=rollout
                    ))
        for shot in options:
            if shot is None:
                continue
            if shot.result.outcome not in WINS:
                shot.following = next_shot(shot.result.layout)
            attacks.append(shot)
            seen.add(stroke_key(shot.route.angle, shot.speed, shot.spin))

    safety = rules["safety"]
    safe = (
        safety is not None and safety["outcome"] == Outcome.MISS
        and safety["hits"] >= 2 and safety["opponentHits"] <= 1
    )
    finalists = sorted(
        coach_attacks(attacks, 5 if safe else 6), key=coach_attack_rank, reverse=True,
    )
    ranked = [describe(shot) for shot in finalists]
    if safe:
        index = next(
            (i for i, shot in enumerate(finalists) if not any(coach_attack_rank(shot)[:3])),
            len(finalists),
        )
        ranked.insert(index, safety)
    return tuple(ranked)


def select_action(model: CoachModel, layout: Layout, candidates: dict[str, dict]):
    result = model.complete(
        "你是九球击球策略助手。坐标单位为米，x沿长边向右、y沿短边向下，角度从向右起顺时针。"
        "0号是母球，必须先碰最小号目标球，合法进9获胜。候选均已在实际出杆角度试打。"
        "hits 是原角度和左右各偏0.65度的三档成功次数，进攻数合法进球，防守数合法交杆。"
        "1/3 的攻球可以选择，但角度容错较小。next.hits 是中央试打停球位置的下一杆成功次数，"
        "防守的 opponentHits 是对手试出的最好回球的进球次数，越少越好。"
        "优先考虑稳定赢球，综合比较本杆进球、下一杆走位和防守效果。"
        '仅输出JSON对象 {"candidate_id":"候选编号"}。',
        dict(
            rules="nine_ball",
            table=dict(length=LENGTH, width=WIDTH, radius=RADIUS, pockets=POCKETS),
            balls=serialize_layout(layout),
            trials=len(OFFSETS),
            candidates=[
                dict(
                    facts(shot),
                    candidate_id=key,
                    tipX=0.0,
                    winHits=shot.get("winHits", 0),
                    pocketed={number: POCKET_NAMES[pocket] for number, pocket in shot["pockets"].items()},
                )
                for key, shot in candidates.items()
            ],
        ),
        COACH_REPLY_TOKEN_LIMIT,
        timeout=MODEL_REQUEST_TIMEOUT,
    )
    identifier = result.get("candidate_id")
    return candidates.get(identifier) if isinstance(identifier, str) else None


def facts(shot: dict) -> dict:
    following = shot["next"]
    return dict(
        first=shot["first"], target=shot["target"], pocket=POCKET_NAMES.get(shot["pocket"]),
        angle=shot["angle"], speed=shot["speed"], tipY=shot["spin"],
        outcome=shot["outcome"], reason=shot["reason"], hits=shot["hits"],
        routeType=shot.get("routeType"),
        cueRailsBefore=shot.get("cueRailsBefore", 0),
        cueRail=shot.get("cueRail"),
        cueStop=next((ball for ball in shot["end"] if ball["id"] == 0), None),
        next={**{key: following[key] for key in ("first", "target", "cut", "hits")},
              "pocket": POCKET_NAMES[following["pocket"]],
              "routeType": following.get("routeType")} if following else None,
        **({"opponentHits": shot["opponentHits"]} if shot["pocket"] is None else {}),
    )


def coach_shot(layout: Layout, strategy: Strategy, analysis_lock, model: CoachModel) -> dict:
    selected = fallback = None
    applied = strategy
    source = "rule"
    with analysis_lock:
        analysis = analyze(layout)
        options = verified_coach_options(layout) if strategy == "ai" else ()
    if strategy == "ai":
        if not options:
            fallback = "当前球形没有通过试打的攻球或防守。"
        elif len(options) == 1:
            selected = options[0]
            fallback = "当前只有这一杆通过试打。"
        else:
            candidates = {f"C{i:03}": shot for i, shot in enumerate(options)}
            try:
                selected = select_action(model, layout, candidates)
            except ModelUnavailable as error:
                if error.reason == "truncated":
                    fallback = "模型在给出候选编号前达到了长度上限，可以重试。"
                else:
                    fallback = COACH_FAILURE_MESSAGES.get(error.reason, "AI 选杆暂时不可用。")
            else:
                if selected:
                    source = "ai"
                else:
                    fallback = "AI 返回的候选编号无效。"
            if selected is None:
                selected = options[0]
        if selected and source == "rule":
            following = selected["next"]
            if selected["pocket"] is None:
                applied = "safety"
            elif following and position_ready(selected["hits"], following["hits"]):
                applied = "position"
            else:
                applied = "greedy"
    else:
        if strategy == "auto":
            applied = analysis["recommended"]
        selected = analysis["choices"].get(applied) or analysis.get(applied)
    if selected is None:
        return dict(contextId=None, shot=None, source=source, fallback=fallback, strategy=None)
    alternatives = {
        STRATEGY_NAMES[key]: facts(shot)
        for key, shot in (("greedy", analysis["choices"].get("greedy")),
                          ("position", analysis["choices"].get("position")),
                          ("safety", analysis.get("safety")),
                          ("combination", analysis.get("combination")),
                          ("bank", analysis.get("bank")))
        if shot is not None
    }
    attack_idea = None
    if selected["pocket"] is None and not any(plan["pocket"] for plan in alternatives.values()):
        route = min(
            (route for tier in route_tiers(layout) for route in tier),
            key=lambda route: route.difficulty,
            default=None,
        )
        if route:
            attack_idea = dict(first=route.first, target=route.target, pocket=POCKET_NAMES[route.pocket])
    context = CoachContext(
        layout, source, str(applied), facts(selected), alternatives,
        model_revision=model.revision, attack_idea=attack_idea,
    )
    return dict(contextId=save_context(context), shot=selected, source=source,
                fallback=fallback, strategy=applied)


def comparison_result(result, angle: float, speed: float, spin: float, hits: int):
    following = next_shot(result.layout) if result.outcome == Outcome.CONTINUE else None
    replay = result.replay()
    evidence = dict(
        angle=angle, speed=speed, tipY=spin, first=result.first, outcome=result.outcome,
        reason=result.reason, cueRail=result.cue_rail,
        pockets={ball: POCKET_NAMES[pocket] for ball, pocket in result.pocketed.items()},
        hits=hits, cueStop=next((ball for ball in replay["end"] if ball["id"] == 0), None),
        next=dict(first=following.route.first, target=following.route.target,
                  pocket=POCKET_NAMES[following.route.pocket], cut=round(following.route.cut, 1),
                  hits=following.hits) if following else None,
    )
    return evidence, dict(replay=replay, **evidence, cueRailLabel=RAIL_NAMES.get(result.cue_rail))


def compare(context: CoachContext, change: Change, analysis_lock) -> tuple[dict, dict]:
    shot = context.comparison_shot
    spin = shot["tipY"] if change.tipY is None else change.tipY
    speed = shot["speed"] if change.speed is None else change.speed
    with analysis_lock:
        results = [trial(context.layout, shot["angle"] + offset, speed, spin) for offset in OFFSETS]
        result = results[1]
        if result is None:
            raise HTTPException(422, "改动后的打法未完成仿真，请试另一种杆法或力度。")
        if shot["cueRail"]:
            hits = sum(legal_rail_escape(sample, shot["first"], shot["cueRail"]) for sample in results)
        elif shot["pocket"] is None:
            hits = sum(sample is not None and sample.outcome == Outcome.MISS for sample in results)
        else:
            hits = sum(sample is not None and (
                sample.outcome in WINS or (
                    sample.outcome == Outcome.CONTINUE
                    and POCKET_NAMES.get(sample.pocketed.get(shot["target"])) == shot["pocket"]
                )
            ) for sample in results)
        return comparison_result(result, shot["angle"], speed, spin, hits)


def update_context(identifier: str, **changes):
    with _context_lock:
        item = _contexts.get(identifier)
        if item:
            _contexts[identifier] = (item[0], replace(item[1], **changes))


def rail_result_text(side: RailSide, first: int, evidence: dict, *, same_angle=False) -> str:
    rail = RAIL_NAMES[side]
    prefix = f'用{spin_name(evidence["tipY"])}试了同一条瞄准线。' if same_angle else ""
    if evidence["cueRail"] == side and evidence["first"] == first and evidence["outcome"] != Outcome.FOUL:
        return prefix + f"从台面{rail}弹回后，母球先碰到 {first} 号，这杆合法。回放时留意母球的弹库点。"
    actual = RAIL_NAMES.get(evidence["cueRail"])
    if actual and actual != rail:
        return prefix + f"这次母球实际走的是{actual}。回放可以看到它先碰了哪一侧。"
    return prefix + f'这次没能从{rail}一库合法解到 {first} 号。试打结果是{evidence["reason"]}。'


def check_rail(request_id: str, context: CoachContext, side: RailSide, analysis_lock,
               spin: float = 0.0, speed: float | None = None) -> dict:
    first = min(n for n, _, _ in context.layout if n)
    with analysis_lock:
        escape = one_rail_escape(context.layout, side, spin, speed)
        if escape:
            angle, velocity, result, hits = escape
            evidence, preview = comparison_result(result, angle, velocity, spin, hits)
    if escape is None:
        update_context(request_id, rail_check=RailCheck(side), comparison=None)
        return dict(
            reply=f"我试了台面{RAIL_NAMES[side]}的几条线路，暂时没找到能一库合法解到 {first} 号的打法。",
            source="rule", comparison=None,
        )
    reference = {**evidence, "pocket": None, "target": first}
    update_context(request_id, rail_check=RailCheck(side, reference), comparison=evidence)
    return dict(reply=rail_result_text(side, first, evidence), source="rule", comparison=preview)


COACH_PROMPT = (
    "你是陪学员站在球桌旁的九球教练。用自然、口语化的中文说话，称呼学员为「你」。"
    "先直接回答他问的事。学员打招呼就自然打招呼，问你是谁就介绍你是 CueMaster 的九球教练。"
    "问题涉及打法时，再给一个现在就能在球桌上做或在回放里看的动作，通常两三句就够。"
    "讲这杆时，说明打哪颗、打哪一袋或防守要留什么局面，并选一个真正影响结果的观察点。"
    "球桌和试打摘要是你的备课资料，不是给学员念的表格。"
    "默认不要报坐标、试打次数、小数、候选编号、策略来源或「复核数据」等系统术语。"
    "学员明确问具体角度、速度或试打次数，才用 measurements 里的数值。提到试打次数时说清楚在数什么。"
    "ballPositions 是大致区域，不足以断言精确瞄点、挡球或解球角度。"
    "追问进攻时，先判断有没有已试出的进攻。若有，讲最直观的一条及要观察的风险；"
    "若没有，就说现在还没试出把握大的进攻。attackIdea 只是一条可以试的思路，不能说它已打进；"
    "没有备选时，带学员检查最低号球到袋口的路线。不要凭空猜哪个球挡住了、哪一袋一定能进。"
    "防守要说留给对手什么局面。对手没试出进球机会，不等于对手无法碰球。"
    "库边以学员屏幕为准。只有本轮结果或当前打法明确给出碰库侧，才能说母球实际碰了哪侧；"
    "对话里提到的库边不是已试出的路线。指定库边没有试出可行线路时，不要承诺能解到球。"
    "例如：『我会先防一杆。先薄碰最低号球，打完看看母球停的位置有没有把对手下一杆变难。』"
    "举例只示范口吻，务必用当前球局的信息。已经试出的对比，先说改动后发生了什么，再告诉学员在回放中看哪里。"
    "普通对话直接用自然中文回答。"
    '学员明确要求试一种不同的杆法或力度且本轮还没试打时，请只输出 {"change":{"tipY":-0.55}} '
    '或 {"change":{"speed":1.55}}，内层仅含一项。高杆用0.5，低杆用-0.55，中杆用0。'
    "同一轮已有 verifiedComparison 时直接解读结果。只有收到试打结果才能说已经试过。"
    "如果学员同时提出多个改动或多库走位设想，先回答整个问题；只试了一个参数时，要说明其余条件还没验证。"
)

def complete_coach_reply(model: CoachModel, payload: dict, history: list[dict[str, str]]) -> dict:
    try:
        return model.complete(COACH_PROMPT, payload, COACH_REPLY_TOKEN_LIMIT, history=history)
    except ModelUnavailable as error:
        if error.reason != "truncated":
            raise
    prompt = COACH_PROMPT + "请直接给出简短答复或所需的试打指令。"
    return model.complete(prompt, payload, COACH_REPLY_TOKEN_LIMIT, history=history)


EXPLICIT_MEASUREMENT = re.compile(
    r"几(?:度|次|米(?:每|/)?秒)|(?:角度|速度|坐标|命中率|成功率|切角|试打次数).{0,5}(?:多少|几个|是几|[?？])"
    r"|(?:多少|什么)(?:的)?(?:角度|速度|坐标)|(?:数据|数值|统计)(?:[?？]|$)|(?:几比几|几进几)"
)
COMPARE_PARAMETERS = re.compile(r"轻一点|重一点|大一点|小一点|轻点|重点|降.{0,3}(?:速|力度)|加.{0,3}(?:速|力度)")
LOG_STYLE = re.compile(
    r"复核数据|试打记录为|候选编号|对手击球次数|仿真日志|[（(]\s*[-+]?\d+\.\d+\s*[,，]\s*[-+]?\d"
    r"|(?<!\d)\d+\s*/\s*\d+(?!\d)|\d+(?:\.\d+)?\s*(?:m/s|米每秒)"
    r"|(?:命中|试打(?:了|中)?|成功)\s*\d+\s*次|\d+\s*次\s*(?:试打|命中)"
)
ATTACK_QUESTION = re.compile(r"进攻|能(?:不能|否).{0,4}进球|想打进")


COACH_FAILURE_MESSAGES = {
    "auth": "模型服务鉴权失败，请在设置里检查密钥和模型权限。",
    "timeout": "模型回复超时，可以重试。",
    "unreachable": "暂时连不上模型服务，可以在设置里测试连接。",
    "truncated": "模型回复达到长度上限。可以把问题拆开后重试。",
    "invalid_response": "模型服务返回了无法读取的回复，可以重试。",
    "limited": "模型服务限流或额度不足，请稍后重试。",
    "log_style": "AI 这次给出了试打日志式的回答，可以重试。",
    "upstream": "模型服务暂时无法回答，请测试连接或稍后重试。",
}
GREETING = re.compile(r"^(?:你好|您好|嗨|哈喽|在吗|hi|hello)[\s。！？!?]*$", re.IGNORECASE)
IDENTITY = re.compile(r"^(?:请问[，, ]*)?(?:你是谁|你是什么|你叫什么(?:名字)?|介绍一下你自己)[\s。！？!?]*$")
SHOT_EXPLANATION = re.compile(r"为什么推荐这一杆|为什么选这杆|这(?:一)?杆怎么打|怎么防守|为什么防守")


def offline_coach_reply(context: CoachContext, comparison: dict | None, question: str) -> str:
    if comparison or not question or ATTACK_QUESTION.search(question) or SHOT_EXPLANATION.search(question):
        return verified_reply(context, comparison, question)
    if GREETING.fullmatch(question):
        return "你好，我是 CueMaster 的九球教练。今天想练瞄准、走位还是防守？"
    if IDENTITY.fullmatch(question):
        return "我是 CueMaster 的九球教练，可以陪你看球形、聊打法，也能用试打帮你比较两种出杆。"
    return ""


def table_area(point: dict | None) -> str | None:
    if point is None:
        return None
    x = "左" if point["x"] < LENGTH / 3 else "右" if point["x"] > LENGTH * 2 / 3 else ""
    y = "上" if point["y"] < WIDTH / 3 else "下" if point["y"] > WIDTH * 2 / 3 else ""
    if x and y:
        return x + y + "区域"
    return (x or y) + "侧中段" if x or y else "球桌中部"


def spin_name(spin: float) -> str:
    return "高杆" if spin > 0 else "低杆" if spin < 0 else "中杆"


def coaching_summary(shot: dict) -> dict:
    following = shot["next"]
    summary = dict(
        first=shot["first"],
        spin=spin_name(shot["tipY"]),
        cueStop=table_area(shot["cueStop"]),
        cueRail=RAIL_NAMES.get(shot["cueRail"]),
        next={key: following[key] for key in ("first", "target", "pocket")} if following else None,
    )
    if "pockets" in shot:
        return {**summary, "potted": shot["pockets"], "result": shot["reason"]}
    if shot["pocket"]:
        return {
            **summary, "target": shot["target"], "pocket": shot["pocket"],
            "routeType": shot["routeType"], "wins": shot["outcome"] in WINS,
        }
    return {
        **summary, "defense": True, "cueBanksFirst": bool(shot["cueRailsBefore"]),
        "opponentFoundAttack": bool(shot["opponentHits"]),
    }


def distinct_alternatives(context: CoachContext) -> dict:
    selected = context.selected
    seen = {(selected["angle"], selected["speed"], selected["tipY"])}
    alternatives = {}
    for name, shot in context.alternatives.items():
        action = (shot["angle"], shot["speed"], shot["tipY"])
        if action not in seen:
            alternatives[name] = coaching_summary(shot)
            seen.add(action)
    return alternatives


def measurements(shot: dict) -> dict:
    values = {
        "speed": shot["speed"],
        "trialsWithExpectedResult": shot["hits"],
        "totalTrials": len(OFFSETS),
        "cueStop": shot["cueStop"],
    }
    if "angle" in shot:
        values["angleDegrees"] = round(shot["angle"], 2)
    if shot["next"]:
        values["next"] = {key: shot["next"][key] for key in ("cut", "hits")}
    return values


def verified_reply(context: CoachContext, comparison: dict | None, question: str = "") -> str:
    selected = context.selected
    if comparison:
        if comparison["outcome"] == Outcome.FOUL:
            return f'这杆犯规了，{comparison["reason"]}。回放时先看看母球最先碰到了哪颗球。'
        pots = comparison["pockets"]
        if not pots:
            if selected["pocket"] is None:
                return "这杆把球权交给对手。回放里比较母球停在哪里，看看从哪个位置接着打更难。"
            return "这次没进球。回放时看看目标球是偏到了袋口哪一边，或者根本没走到袋口。"
        ball, pocket = next(iter(pots.items()))
        following = comparison["next"]
        cue_stop = table_area(comparison["cueStop"])
        if following:
            return f'这次 {ball} 号进了{pocket}。看母球停到{cue_stop}以后，接打 {following["first"]} 号顺不顺手。'
        return f'这次 {ball} 号进了{pocket}。把两杆回放对照着看，留意母球最后停在哪儿。'

    first, target, pocket = selected["first"], selected["target"], selected["pocket"]
    if not pocket:
        if ATTACK_QUESTION.search(question):
            attack = next((context.alternatives[key] for key in ("兼顾下一杆", "当前进球优先", "传球", "翻袋")
                           if key in context.alternatives and context.alternatives[key]["pocket"]), None)
            if attack:
                cue = (f'先碰 {attack["first"]} 号，把 {attack["target"]} 号送进{attack["pocket"]}'
                       if attack["first"] != attack["target"]
                       else f'试着打 {attack["target"]} 号进{attack["pocket"]}')
                return f'有，可以{cue}。回放时多看一眼母球停在哪儿，看看打进以后还有没有下一杆。'
            if context.attack_idea:
                idea = context.attack_idea
                line = (f'用 {idea["first"]} 号传 {idea["target"]} 号去{idea["pocket"]}'
                        if idea["first"] != idea["target"] else f'{idea["first"]} 号通往{idea["pocket"]}')
                return f'可以先看看{line}这条线。这条路还没确认能打进，想转攻可以先试一杆。'
            return (
                f'这局还没试出把握大的进攻。你可以先看 {first} 号到哪个袋口有直线，'
                "再看母球能不能碰到把球送向那只袋的那一侧。"
            )
        rail = RAIL_NAMES.get(selected["cueRail"], "一库")
        action = f"母球先碰{rail}再碰" if selected["cueRailsBefore"] else "先碰"
        return f'我会先防一杆，{action} {first} 号。出杆后盯一下母球，看看它停下来时对手还有没有顺手的进球线。'

    rod = spin_name(selected["tipY"])
    action = (f'用{rod}先碰 {first} 号，把 {target} 号送进{pocket}'
              if target != first else f'用{rod}打 {target} 号进{pocket}')
    if selected["outcome"] in WINS:
        return f'{action}，打进这杆就赢了。先看准首碰的球和进袋线。'
    if selected["next"]:
        return f'{action}。别只盯球进没进，再看母球停下来以后，能不能顺着球桌上的线接打 {selected["next"]["first"]} 号。'
    return f'{action}。打完多看一眼母球停在哪儿，练习时试着给下一颗球留一条更顺的进球线。'


def coach_chat(request: ChatRequest, analysis_lock, model: CoachModel) -> dict:
    context = get_context(request.contextId)
    if context.model_revision != model.revision:
        raise HTTPException(410, "模型配置已更新，请重新打开这杆的教练会话。")
    comparison = preview = None
    question = request.message.strip()
    change = request.change
    if change is None:
        sides = dict.fromkeys(RAIL_WORDS[word] for word in RAIL_REQUEST.findall(question))
        if len(sides) == 1:
            change = Change(cueRail=next(iter(sides)))
    if change and change.cueRail:
        return check_rail(request.contextId, context, change.cueRail, analysis_lock)
    exact_data = bool(EXPLICIT_MEASUREMENT.search(question))
    payload = dict(
        ballPositions=[dict(ball=n, area=table_area({"x": x, "y": y})) for n, x, y in context.layout],
        selected=coaching_summary(context.selected),
        alternatives=distinct_alternatives(context),
        attackIdea=context.attack_idea,
        question=question or "像在球桌旁带我练习一样，告诉我这一杆为什么这么打、出杆时看哪里。",
        previousComparison=coaching_summary(context.comparison) if context.comparison else None,
    )
    if context.rail_check:
        payload["railSearch"] = {
            "side": RAIL_NAMES[context.rail_check.side],
            "found": context.rail_check.shot is not None,
        }
    reference = context.comparison_shot
    if exact_data:
        payload["measurements"] = measurements(reference)
    elif COMPARE_PARAMETERS.search(question):
        payload["speedForRelativeChange"] = reference["speed"]
    history = [message.model_dump() for message in request.history]
    try:
        reply = None
        if change is None:
            reply = complete_coach_reply(model, payload, history)
            if "change" in reply and request.message:
                try:
                    change = Change.model_validate(reply["change"])
                except ValidationError:
                    raise HTTPException(422, "请指定一种杆法或一个有效的出杆速度。") from None
        if change:
            if change.cueRail:
                return check_rail(request.contextId, context, change.cueRail, analysis_lock)
            if context.rail_check and context.rail_check.shot is None:
                return check_rail(request.contextId, context, context.rail_check.side, analysis_lock,
                                  spin=change.tipY if change.tipY is not None else 0.0, speed=change.speed)
            comparison, preview = compare(context, change, analysis_lock)
            update_context(request.contextId, comparison=comparison)
            if reference["cueRail"]:
                return dict(
                    reply=rail_result_text(reference["cueRail"], reference["first"], comparison, same_angle=True),
                    source="rule", comparison=preview,
                )
            result_summary = coaching_summary(comparison)
            if comparison["speed"] != reference["speed"]:
                result_summary["strengthChange"] = (
                    "比原来重" if comparison["speed"] > reference["speed"] else "比原来轻"
                )
            payload["verifiedComparison"] = result_summary
            if exact_data:
                payload["comparisonMeasurements"] = measurements(comparison)
            reply = complete_coach_reply(model, payload, history)
        message = reply.get("reply") if reply else None
        if not isinstance(message, str) or not message.strip():
            failure = "invalid_response"
        elif not exact_data and LOG_STYLE.search(message):
            failure = "log_style"
        else:
            return dict(reply=message.strip()[:1200], source="ai", comparison=preview)
    except ModelUnavailable as error:
        failure = error.reason
    return dict(
        reply=offline_coach_reply(context, comparison, question),
        source="rule",
        notice=COACH_FAILURE_MESSAGES.get(failure, COACH_FAILURE_MESSAGES["upstream"]),
        comparison=preview,
    )
