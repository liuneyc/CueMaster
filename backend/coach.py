"""Qwen shot selection and coaching grounded in local Pooltool results."""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import logging
import os
from random import Random
from threading import Lock
from time import monotonic
from typing import Literal
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .physics import (
    LENGTH, WIDTH, RADIUS, POCKETS, MIN_STROKE_SPEED, MAX_STROKE_SPEED,
    Layout, Outcome, serialize_layout,
)
from .planner import OFFSETS, SPEEDS, SPINS, WINS, analyze, describe, next_shot, route_tiers, score, trial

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
CONTEXT_TTL = 30 * 60
CONTEXT_LIMIT = 128
logger = logging.getLogger(__name__)


class ModelUnavailable(Exception):
    pass


@dataclass(frozen=True)
class CoachModel:
    url: str
    name: str
    api_key: str = field(repr=False)

    def complete(self, system: str, payload: dict, max_tokens: int) -> dict:
        request = Request(
            self.url,
            data=json.dumps({
                "model": self.name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                "temperature": 0,
                "max_tokens": max_tokens,
            }, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.api_key:
            request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urlopen(request, timeout=20) as response:
                completion = json.loads(response.read(256 * 1024))
            content = completion["choices"][0]["message"]["content"].strip()
            if content.startswith("```") and content.endswith("```"):
                content = content.partition("\n")[2][:-3].strip()
            result = json.loads(content)
            if isinstance(result, dict):
                return result
        except (URLError, OSError, ValueError, AttributeError, TypeError, KeyError, IndexError) as error:
            logger.warning("Coach completion failed (%s)", type(error).__name__)
            raise ModelUnavailable from error
        raise ModelUnavailable


def configured_model() -> CoachModel | None:
    base_url = os.getenv("CUEMASTER_LLM_BASE_URL", "").strip().rstrip("/")
    name = os.getenv("CUEMASTER_LLM_MODEL", "").strip()
    try:
        url = urlsplit(base_url)
        if (
            not name or url.scheme not in ("http", "https") or not url.hostname
            or url.username or url.password or url.query or url.fragment
        ):
            return None
    except ValueError:
        return None
    return CoachModel(base_url + "/chat/completions", name, os.getenv("CUEMASTER_LLM_API_KEY", "").strip())


@dataclass(frozen=True)
class CoachContext:
    layout: Layout
    source: Literal["ai", "rule"]
    strategy: str
    selected: dict
    alternatives: dict
    comparison: dict | None = None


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

    @model_validator(mode="after")
    def single_parameter(self):
        if (self.tipY is None) == (self.speed is None):
            raise ValueError("每次试打只改击点或力度中的一项")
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


def select_action(model: CoachModel, layout: Layout, candidates: dict):
    result = model.complete(
        "你是九球击球策略助手。坐标单位为米，x沿长边向右、y沿短边向下，角度从向右起顺时针。"
        "0号是母球，必须先碰最小号目标球，合法进9获胜。选择兼顾进球稳定性和下一杆的打法。"
        '仅输出JSON对象 {"candidate_id":"候选编号"}。',
        dict(
            rules="nine_ball",
            table=dict(length=LENGTH, width=WIDTH, radius=RADIUS, pockets=POCKETS),
            balls=serialize_layout(layout),
            candidates=[
                dict(first=route.first, target=route.target, pocket=route.pocket,
                     angle=route.angle, speed=speed, tipX=0.0, tipY=spin,
                     cut=round(route.cut, 4), travel=round(route.travel, 6), candidate_id=key)
                for key, (route, speed, spin) in candidates.items()
            ],
        ),
        200,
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
    if strategy == "ai":
        candidates = candidates_for(layout)
        fallback = "当前球形没有可供 AI 选择的进攻路线。"
        if candidates:
            try:
                action = select_action(model, layout, candidates)
            except ModelUnavailable:
                action = None
                fallback = "AI 选杆暂时不可用。"
            else:
                fallback = "AI 返回的候选编号无效。"
            if action:
                with analysis_lock:
                    checked = score(layout, *action)
                    if checked and checked.hits >= 2:
                        if checked.result.outcome not in WINS:
                            checked.following = next_shot(checked.result.layout)
                        selected = describe(checked)
                if selected:
                    source = "ai"
                    fallback = None
                else:
                    fallback = "AI 选择的一杆未通过三档试打。"
    with analysis_lock:
        analysis = analyze(layout)
    if selected is None:
        if strategy in ("ai", "auto"):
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
    context = CoachContext(layout, source, str(applied), facts(selected), alternatives)
    return dict(contextId=save_context(context), shot=selected, source=source,
                fallback=fallback, strategy=applied)


def compare(context: CoachContext, change: Change, analysis_lock) -> tuple[dict, dict]:
    shot = context.selected
    spin = shot["tipY"] if change.tipY is None else change.tipY
    speed = shot["speed"] if change.speed is None else change.speed
    if (spin, speed) == (shot["tipY"], shot["speed"]):
        raise HTTPException(422, "请选择和原打法不同的杆法或力度。")
    with analysis_lock:
        results = [trial(context.layout, shot["angle"] + offset, speed, spin) for offset in OFFSETS]
        result = results[1]
        if result is None:
            raise HTTPException(422, "改动后的打法未完成仿真，请试另一种杆法或力度。")
        following = next_shot(result.layout) if result.outcome == Outcome.CONTINUE else None
        replay = result.replay()
    if shot["pocket"] is None:
        hits = sum(sample is not None and sample.outcome == Outcome.MISS for sample in results)
    else:
        hits = sum(sample is not None and (
            sample.outcome in WINS or (
                sample.outcome == Outcome.CONTINUE
                and POCKET_NAMES.get(sample.pocketed.get(shot["target"])) == shot["pocket"]
            )
        ) for sample in results)
    evidence = dict(
        speed=speed, tipY=spin, first=result.first, outcome=result.outcome, reason=result.reason,
        pockets={ball: POCKET_NAMES[pocket] for ball, pocket in result.pocketed.items()},
        hits=hits, cueStop=next((ball for ball in replay["end"] if ball["id"] == 0), None),
        next=dict(first=following.route.first, target=following.route.target,
                  pocket=POCKET_NAMES[following.route.pocket], cut=round(following.route.cut, 1),
                  hits=following.hits) if following else None,
    )
    return evidence, dict(replay=replay, **evidence)


COACH_PROMPT = (
    "你是 CueMaster 九球教练。用简洁中文解释当前打法或回答球桌问题。"
    "只用复核数据中的首碰、试打命中次数、母球停点、下一杆和对照方案支持事实陈述。"
    "三档试打次数不是进球概率。坐标是米，x向右，y向下。tipY正值为高杆，负值为低杆；"
    "来源为rule时说是现有策略的打法。没有试打记录的结果要明确待验证。"
    '默认只输出JSON {"reply":"两到三句中文"}。'
    '仅当用户明确要求试一种不同的杆法或力度且本轮尚未试打时，可输出 {"change":{"tipY":-0.55}} '
    '或 {"change":{"speed":1.55}}，内层仅含一项。高杆用0.5，低杆用-0.55，中杆用0。'
    "同一轮已有试打结果时，直接解读结果。"
)


def verified_reply(context: CoachContext, comparison: dict | None) -> str:
    shot = comparison or context.selected
    count = len(OFFSETS)
    label = "偏差试打命中" if context.selected["pocket"] else "偏差试打合法交杆"
    reply = f'{shot["reason"]}，{label} {shot["hits"]}/{count} 次。'
    if comparison:
        reply += f'原打法为 {context.selected["hits"]}/{count} 次。'
    following = shot["next"]
    if following:
        reply += f'从母球停点接打 {following["first"]} 号，试打进球 {following["hits"]}/{count} 次。'
    return reply


def coach_chat(request: ChatRequest, analysis_lock, model: CoachModel) -> dict:
    context = get_context(request.contextId)
    comparison = preview = None
    payload = dict(
        source=context.source, strategy=STRATEGY_NAMES.get(context.strategy, "AI 选杆"),
        board=serialize_layout(context.layout), selected=context.selected,
        alternatives=context.alternatives, offsets=OFFSETS,
        history=[message.model_dump() for message in request.history],
        question=request.message or "用两到三句解释为什么推荐这一杆。",
        previousComparison=context.comparison,
    )
    try:
        change = request.change
        reply = None
        if change is None:
            reply = model.complete(COACH_PROMPT, payload, 600)
            if "change" in reply and request.message:
                try:
                    change = Change.model_validate(reply["change"])
                except ValidationError:
                    raise HTTPException(422, "请指定一种杆法或一个有效的出杆速度。") from None
        if change:
            comparison, preview = compare(context, change, analysis_lock)
            with _context_lock:
                item = _contexts.get(request.contextId)
                if item:
                    _contexts[request.contextId] = (item[0], replace(item[1], comparison=comparison))
            reply = model.complete(COACH_PROMPT, {**payload, "verifiedComparison": comparison}, 600)
        message = reply.get("reply") if reply else None
        if isinstance(message, str) and message.strip():
            return dict(reply=message.strip()[:1200], source="ai", comparison=preview)
    except ModelUnavailable:
        pass
    return dict(reply=verified_reply(context, comparison), source="rule", comparison=preview)
