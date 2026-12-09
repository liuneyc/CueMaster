"""Exercise the normal webpage against a running CueMaster server."""

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from player_browser import exercise_player
from practice_browser import exercise_continuation
from setup_browser import drag_ball, exercise_break, load_preset, open_editor


def run(url: str, chromium: str | None, screenshots: Path | None):
    with sync_playwright() as driver:
        browser = driver.chromium.launch(headless=True, executable_path=chromium)
        page = browser.new_page(viewport={"width": 1360, "height": 920})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.wait_for_load_state("networkidle", timeout=120000)
        table = page.request.get(url + "/api/table").json()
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
            page.get_by_role("button", name=name, exact=True).click()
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
        page.get_by_role("button", name="九球规则").click()
        expect(page.locator(".rules")).to_be_visible()
        page.get_by_role("button", name="收起规则").click()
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
