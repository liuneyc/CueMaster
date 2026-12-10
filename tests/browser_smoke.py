"""Exercise the normal webpage against a running CueMaster server."""

import argparse
from pathlib import Path

from playwright.sync_api import TimeoutError, expect, sync_playwright
from player_browser import exercise_player
from practice_browser import exercise_continuation
from setup_browser import drag_ball, exercise_break, load_preset, open_editor, screen


def expect_preview_endpoints(page, table, strategy_button, shot):
    canvas = page.locator(".stage .table-canvas")
    canvas.evaluate("""canvas => {
      const context = canvas.getContext("2d");
      const {beginPath, lineTo, stroke} = context;
      const endpoints = [];
      let last;
      context.beginPath = function () {
        last = undefined;
        return beginPath.call(this);
      };
      context.lineTo = function (x, y) {
        last = [x, y];
        return lineTo.call(this, x, y);
      };
      context.stroke = function (...args) {
        if (last && !args.length) endpoints.push([this.lineWidth, ...last]);
        return stroke.apply(this, args);
      };
      canvas.previewEndpoints = endpoints;
      canvas.restorePreviewContext = () => {
        delete context.beginPath;
        delete context.lineTo;
        delete context.stroke;
      };
    }""")
    strategy_button.click()
    logical_canvas = dict(x=0, y=0, width=1040, height=600)
    endpoints = [
        (2.4, *screen(table, logical_canvas, *shot["pocketEntries"][str(shot["target"])])),
        (1.7, *screen(table, logical_canvas, *shot["next"]["targetPath"][-1])),
    ]
    try:
        page.wait_for_function(
            """expected => {
              const {previewEndpoints} = document.querySelector(".stage .table-canvas");
              return expected.every(([width, x, y]) =>
                previewEndpoints.some(([w, px, py]) =>
                  Math.abs(w - width) < 0.001 && Math.hypot(x - px, y - py) < 0.01));
            }""",
            arg=endpoints,
            timeout=5000,
        )
    except TimeoutError as error:
        drawn = canvas.evaluate("canvas => canvas.previewEndpoints")
        raise AssertionError(f"Expected preview endpoints {endpoints}, got {drawn}") from error
    finally:
        canvas.evaluate("canvas => canvas.restorePreviewContext()")


def exercise_rules(page, screenshots):
    mast = page.get_by_role("banner")
    trigger = mast.get_by_role("button", name="九球规则")
    mode = mast.get_by_role("group", name="训练模式")
    coach = mode.get_by_role("button", name="教练演示")
    player = mode.get_by_role("button", name="自己击球")
    status = page.locator(".stage-head").inner_text()
    coach_text = page.locator(".mast-page p").inner_text()

    player.click()
    expect(player).to_have_attribute("aria-pressed", "true")
    expect(mast).to_contain_text("拖动瞄准线调整方向")
    coach.click()
    expect(coach).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".mast-page p")).to_have_text(coach_text)

    for width, height in [(1360, 920), (390, 844), (320, 568)]:
        page.set_viewport_size({"width": width, "height": height})
        expect(mast.get_by_role("heading", name="九球训练台")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        trigger.click()
        dialog = page.get_by_role("dialog", name="九球规则")
        expect(dialog).to_be_visible()
        expect(dialog.get_by_role("heading", name="九球规则", exact=True)).to_be_focused()
        expect(dialog.get_by_text("每赢一局记 1 分。")).to_be_visible()
        expect(dialog.get_by_text("7 比 6", exact=False)).to_be_visible()
        expect(dialog.get_by_role("link", name="WPA 九球比赛规则")).to_be_attached()
        close = dialog.get_by_role("button", name="关闭九球规则")
        if screenshots:
            page.screenshot(path=screenshots / f"rules-{width}.png", animations="disabled")
        if width <= 390:
            content = dialog.get_by_role("region", name="规则正文")
            content.focus()
            page.keyboard.press("End")
            page.wait_for_function("document.querySelector('.rules-content').scrollTop > 0")
            expect(close).to_be_in_viewport()
        if width == 390:
            close.click()
        else:
            page.keyboard.press("Escape")
        expect(dialog).to_have_count(0)
        expect(trigger).to_be_focused()
        expect(coach).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".stage-head")).to_have_text(status, use_inner_text=True)


def run(url: str, chromium: str | None, screenshots: Path | None):
    with sync_playwright() as driver:
        browser = driver.chromium.launch(headless=True, executable_path=chromium)
        page = browser.new_page(viewport={"width": 1360, "height": 920})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.wait_for_load_state("networkidle", timeout=120000)
        table = page.request.get(url + "/api/table").json()
        expect(page.get_by_role("button", name="教练演示")).to_be_disabled()
        exercise_break(page, table, screenshots)
        load_preset(page, "8 号接 9 号")
        lesson = table["presets"]["lesson"]["balls"]
        preset_analysis = page.request.post(
            url + "/api/analyze", data={"balls": lesson}
        ).json()
        play = page.get_by_role("button", name="击这一杆", exact=True)
        reset = page.get_by_role("button", name="回到初始球形")
        advice = page.locator(".explanation p")
        expect(play).to_be_enabled(timeout=90000)
        if screenshots:
            screenshots.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=screenshots / "desktop.png", full_page=True)
        for name, strategy in [("当前进球优先", "greedy"), ("兼顾下一杆", "position")]:
            button = page.get_by_role("button", name=name, exact=True)
            if strategy == "greedy":
                expect_preview_endpoints(page, table, button, preset_analysis["choices"][strategy])
            else:
                button.click()
            expect(advice).to_contain_text(
                f"{preset_analysis['choices'][strategy]['next']['cut']}°"
            )
        play.click()
        expect(page.locator(".log-row")).to_have_count(1, timeout=20000)
        expect(play).to_be_enabled()
        expect(page.locator(".aim-row")).to_contain_text("9 号球")
        reset.click()
        expect(page.locator(".aim-row")).to_contain_text("8 号球")
        page.get_by_role("button", name="连续演示").click()
        expect(page.locator(".empty-advice h3")).to_have_text("清台获胜", timeout=30000)
        expect(page.locator(".log-row")).to_have_count(2)
        undo = page.get_by_role("button", name="回到上一步")
        undo.click()
        expect(page.locator(".aim-row")).to_contain_text("9 号球")
        expect(page.locator(".log-row")).to_have_count(1)
        undo.click()
        expect(page.locator(".aim-row")).to_contain_text("8 号球")
        expect(page.locator(".log-row")).to_have_count(0)
        expect(page.get_by_role("button", name="兼顾下一杆")).to_have_attribute(
            "aria-pressed", "true"
        )
        reset.click()
        expect(play).to_be_enabled()
        old_advice = advice.inner_text()
        dialog = open_editor(page)
        nine = next(b for b in lesson if b["id"] == 9)
        drag_ball(page, dialog, table, nine, (1.37, 0.60))
        dialog.get_by_role("button", name="应用球形").click()
        expect(page.get_by_role("heading", name="自定义练习")).to_be_visible()
        expect(play).to_be_enabled()
        custom_advice = advice.inner_text()
        assert old_advice != custom_advice
        play.click()
        reset.click()  # also cancels an animation in flight
        expect(advice).to_have_text(custom_advice)
        expect(page.locator(".log-row")).to_have_count(0)
        page.get_by_role("button", name="摆球设置").click()
        page.get_by_role("button", name="7 号球", exact=True).click()
        expect(page.locator(".setup-count")).to_contain_text("3 / 9")
        expect(page.locator("footer")).to_contain_text("2 颗目标球")
        page.get_by_role("button", name="8 号接 9 号").click()
        page.get_by_role("button", name="应用球形").click()
        expect(advice).to_have_text(old_advice)
        exercise_rules(page, screenshots)
        page.set_viewport_size({"width": 390, "height": 844})
        expect(play).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if screenshots:
            page.screenshot(path=screenshots / "mobile.png", full_page=True)
        assert not errors, errors
        exercise_player(browser, url, table, preset_analysis["choices"], screenshots)
        exercise_continuation(browser, url, table)
        browser.close()
        print(
            "Passed break, draft editing, coach and manual play, replay, retry, reset and touch controls."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--chromium", help="Optional installed Chromium executable")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    run(args.url.rstrip("/"), args.chromium, args.screenshots)
