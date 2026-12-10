import { useEffect, useRef } from "react";
import { Icon } from "./Icons";

export function RulesDialog({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const title = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    title.current?.focus();
    return () => el.close();
  }, []);

  return (
    <dialog
      ref={dialog}
      className="rules-dialog"
      aria-labelledby="rules-title"
      onClose={onClose}
    >
      <header className="rules-head">
        <div className="section-title">
          <span className="icon-tile">
            <Icon name="book" />
          </span>
          <h2 id="rules-title" ref={title} tabIndex={-1}>
            九球规则
          </h2>
        </div>
        <button
          type="button"
          className="icon-button"
          aria-label="关闭九球规则"
          onClick={() => dialog.current?.close()}
        >
          <Icon name="close" />
        </button>
      </header>
      <div className="rules-content" role="region" aria-label="规则正文" tabIndex={0}>
        <section>
          <h3>怎么赢局与记分</h3>
          <p>
            合法打进 9 号球就赢下该局。如果台面上最小的是 2 号，可以先碰
            2 号，再由它撞进 9 号，提前赢局。对手因连续三次犯规被判负时，你也赢下该局。
          </p>
          <p>
            <strong>每赢一局记 1 分。</strong>1 至 8 号球进袋只影响球局进程。赛前约定要抢几局，先达到该胜局数的一方赢下整场。
          </p>
          <p className="rules-example">
            <strong>记分示例</strong>
            「抢 7」从 0 比 0 开始，每局结束给胜者加 1 分。打到 6 比 6 时，下一局的胜者以 7 比 6 赢下整场。
          </p>
        </section>
        <section>
          <h3>摆球与开球</h3>
          <ul>
            <li>
              <strong>摆球与开球顺序。</strong>把 1 至 9 号球摆成紧密的菱形，1 号在朝向开球端的顶点，9 号在菱形中央的置球点。首局由比球胜者选择谁开球，之后双方轮流开球。
            </li>
            <li>
              <strong>开球要求。</strong>把母球放在开球线后，先碰 1 号。没有目标球入袋时，至少四颗目标球须碰库，否则判犯规。
            </li>
            <li>
              <strong>三球开球规则。</strong>WPA 排名赛还要求入袋或球心越过开球线的目标球合计至少三颗，例如进一颗、另有两颗越线。若只欠三球要求，对手可以从停点直接出杆，或将球权交还给开球者。此时若开球进了 9 号，先把 9 号复位。
            </li>
          </ul>
        </section>
        <section>
          <h3>合法击球、续打与推球</h3>
          <ul>
            <li>
              <strong>先碰最小号球。</strong>母球必须先接触台面上号码最小的目标球。首碰后，须有球入袋或至少一颗球碰库，母球碰库也算。九球无需提前报球或报袋。
            </li>
            <li>
              <strong>什么时候换人。</strong>正常击球合法进球后由同一人续打，合法未进则对手从母球停点出杆。合法防守也按这个规则交杆。
            </li>
            <li>
              <strong>推球（Push Out）。</strong>开球无犯规后，第二杆的击球者可以先向裁判声明推球。这一杆免除先碰最小号球和碰库要求，其余犯规规则照常。推球合法时，由对手选择自己接打或交还给推球者。若开球只欠三球要求，只有接回球权的开球者可以推球。
            </li>
          </ul>
        </section>
        <section>
          <h3>犯规、自由球与 9 号复位</h3>
          <ul>
            <li>
              <strong>常见犯规。</strong>母球落袋、球出界、打空、先碰错球、首碰后既无球进袋也无球碰库、连击、碰动球或球还在移动时出杆。
            </li>
            <li>
              <strong>自由球和复位。</strong>普通犯规后由对手接手，可在台面上选合法位置摆放母球。9 号在犯规或推球时入袋，或被打出台面，须放回置球点，受阻时按规则沿纵向中线复位。其余目标球进袋后留在袋中。
            </li>
            <li>
              <strong>连续三犯。</strong>同一选手在同一局内连续犯规，期间自己没有打出合法一杆。裁判须在该选手两犯后再次上台时提醒，受提醒后再犯即输掉该局。若未提醒，下一次犯规仍按第二次处理。
            </li>
          </ul>
        </section>
        <section>
          <h3>在 CueMaster 里练习</h3>
          <p>
            「球局记录」逐杆显示击球和判定结果。合法未进时，你可以从母球停点继续练习。犯规后可以撤回，也可以选择「摆自由球继续」，再确认母球位置。
          </p>
        </section>
        <div className="rules-sources">
          <a
            href="https://wpapool.com/wp-content/uploads/2026/10/WPA-Rules-2026-10-21-211.pdf#page=22"
            target="_blank"
            rel="noreferrer"
          >
            WPA 九球比赛规则
          </a>
          <a
            href="https://wpapool.com/wp-content/uploads/2026/10/WPA-Regs-2026-10-21-211.pdf#page=8"
            target="_blank"
            rel="noreferrer"
          >
            WPA 三球开球规则
          </a>
        </div>
      </div>
    </dialog>
  );
}
