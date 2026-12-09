"""Manual-practice acceptance scenarios, called by browser_smoke.py."""

from math import hypot
from playwright.sync_api import expect
from setup_browser import drag_ball, load_preset, open_editor, screen


def exercise_player(browser, url, table, coach, screenshots):
    page = browser.new_page(viewport={"width": 1360, "height": 920})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    btn = lambda name: page.get_by_role("button", name=name, exact=True)
    load_preset(page, "8 号接 9 号")
    btn("自己击球").click()
    fire = btn("出杆")
    expect(fire).to_be_enabled(timeout=90000)
    angle = page.get_by_label("当前角度")
    power = page.get_by_label("出杆速度")
    tip = page.locator(".tip-ball")
    expect(power).to_have_value(str(coach["position"]["speed"]))
    if screenshots:
        page.screenshot(path=screenshots / "player-desktop.png", full_page=True)
    page.get_by_label("参考策略").select_option("greedy")
    expect(power).to_have_value(str(coach["position"]["speed"]))
    btn("采用教练参数").click()
    expect(power).to_have_value(str(coach["greedy"]["speed"]))
    page.get_by_label("参考策略").select_option("position")
    btn("采用教练参数").click()

    def hit():
        with page.expect_response("**/api/shoot") as response:
            fire.click()
        assert response.value.ok
        return response.value.request.post_data_json, response.value.json()

    sent, first = hit()
    assert (
        sent["angle"] == coach["position"]["angle"]
        and first["end"] == coach["position"]["end"]
    )
    expect(page.locator(".log-row")).to_have_count(1, timeout=20000)
    expect(fire).to_be_enabled()
    cue = next(b for b in first["end"] if b["id"] == 0)
    canvas = page.locator(".table-canvas")
    box = canvas.bounding_box()
    # Keep one press throughout: the displayed direction must change before release.
    page.mouse.move(*screen(table, box, cue["x"], cue["y"] - 0.4))
    page.mouse.down()
    expect(angle).to_have_text("270.0°")
    page.mouse.move(*screen(table, box, cue["x"] - 0.4, cue["y"]), steps=5)
    expect(angle).to_have_text("180.0°")
    page.mouse.move(*screen(table, box, cue["x"] + 0.5, cue["y"]), steps=5)
    expect(angle).to_have_text("0.0°")
    page.mouse.up()
    page.mouse.move(*screen(table, box, cue["x"], cue["y"] - 0.4))
    expect(angle).to_have_text("0.0°")
    btn("减小 0.1 度").click()
    expect(angle).to_have_text("359.9°")
    btn("增加 0.1 度").click()
    expect(angle).to_have_text("0.0°")
    power.press("Home")
    t = tip.bounding_box()
    page.mouse.move(t["x"] + t["width"] / 2, t["y"] + t["height"] / 2)
    page.mouse.down()
    page.mouse.move(t["x"] + 0.66 * t["width"], t["y"] + 0.66 * t["height"], steps=5)
    page.mouse.up()
    expect(page.locator(".tip-name")).to_have_text("右低杆")
    before = angle.inner_text()
    sent, failed = hit()
    assert sent["tipX"] > 0 and sent["tipY"] < 0 and sent["speed"] == 0.05
    assert failed["outcome"] == "foul" and failed["first"] is None
    retry = btn("回到上一步")
    expect(page.get_by_role("button", name="摆自由球继续")).to_be_visible(timeout=20000)
    expect(page.locator(".log-row")).to_have_count(2)
    retry.click()
    expect(fire).to_be_enabled()
    expect(power).to_have_value("0.05")
    expect(angle).to_have_text(before)
    expect(page.locator(".tip-name")).to_have_text("右低杆")
    expect(page.locator(".log-row")).to_have_count(1)
    btn("采用教练参数").click()
    sent, win = hit()
    assert sent["balls"] == first["end"] and win["outcome"] == "clear"
    expect(page.locator(".player-panel h3").filter(has_text="清台获胜")).to_be_visible(
        timeout=20000
    )
    assert all("自己击球" in row for row in page.locator(".log-row").all_inner_texts())
    btn("回到初始球形").click()
    expect(fire).to_be_enabled()
    held = []
    page.route("**/api/shoot", lambda route: held.append(route))
    fire.click()
    expect(fire).to_be_disabled()
    btn("回到初始球形").click()
    expect(fire).to_be_enabled()
    assert len(held) == 1
    held[0].abort()
    page.unroute("**/api/shoot")
    expect(page.locator(".log-row")).to_have_count(0)
    assert not errors, errors
    page.close()

    mobile = browser.new_page(
        viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True
    )
    mobile.on("pageerror", lambda e: errors.append(str(e)))
    # The seven blocks direct contact with the six. Coach a one-cushion escape.
    blocked = [
        {"id": n, "x": x, "y": y}
        for n, x, y in [
            (0, 0.32, 0.50),
            (6, 0.54, 0.50),
            (7, 0.46, 0.50),
            (9, 0.62, 0.50),
        ]
    ]
    mobile.route(
        "**/api/table",
        lambda route: route.fulfill(
            json={
                **table,
                "defaultPreset": "lesson",
                "presets": {
                    **table["presets"],
                    "lesson": {**table["presets"]["lesson"], "balls": blocked},
                },
            }
        ),
    )
    mobile.goto(url)
    button = lambda n: mobile.get_by_role("button", name=n, exact=True)
    expect(mobile.locator(".aim-row")).to_contain_text("一库解球", timeout=90000)
    expect(mobile.locator(".explanation")).to_contain_text("合法交杆")
    button("连续演示").tap()
    expect(button("教练示范下一杆")).to_be_visible(timeout=20000)
    expect(mobile.locator(".log-row")).to_have_count(1)
    button("教练示范下一杆").tap()
    expect(mobile.locator(".log-row")).to_have_count(2, timeout=20000)
    button("回到上一步").tap()
    expect(mobile.locator(".log-row")).to_have_count(1)
    button("我来解球").tap()
    expect(button("出杆")).to_be_enabled(timeout=20000)
    button("回到上一步").tap()
    expect(button("教练演示")).to_have_attribute("aria-pressed", "true")
    expect(mobile.locator(".log-row")).to_have_count(0)
    expect(mobile.locator(".aim-row")).to_contain_text("一库解球")
    button("当前进球优先").tap()
    button("自己击球").tap()
    expect(button("出杆")).to_be_enabled(timeout=90000)
    expect(button("采用教练参数")).to_be_disabled()
    expect(mobile.get_by_label("出杆速度")).to_have_value("1.55")
    expect(mobile.get_by_label("当前角度")).to_have_text("0.0°")
    guide = mobile.get_by_label("显示轨迹")
    guide.tap()
    expect(guide).not_to_be_checked()
    guide.tap()
    expect(guide).to_be_checked()
    cv = mobile.locator(".table-canvas")
    cv.scroll_into_view_if_needed()
    box = cv.bounding_box()
    mx, my = screen(table, box, 0.8, 0.25)
    mobile.touchscreen.tap(mx, my)
    assert mobile.get_by_label("当前角度").inner_text() != "0.0°"
    # Playwright's touchscreen helper supports taps; send a native touch sequence for drag.
    touch = mobile.context.new_cdp_session(mobile)

    def finger(event, x, y):
        sx, sy = screen(table, box, x, y)
        touch.send(
            "Input.dispatchTouchEvent",
            {"type": event, "touchPoints": [{"x": sx, "y": sy}]},
        )

    finger("touchStart", 0.8, 0.25)
    finger("touchMove", 0.32, 0.85)
    expect(mobile.get_by_label("当前角度")).to_have_text("90.0°")
    finger("touchMove", 0.82, 0.5)
    expect(mobile.get_by_label("当前角度")).to_have_text("0.0°")
    touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    touch.detach()
    pad = mobile.locator(".tip-ball")
    pad.scroll_into_view_if_needed()
    t = pad.bounding_box()
    mobile.touchscreen.tap(t["x"] + 0.14 * t["width"], t["y"] + 0.14 * t["height"])
    expect(mobile.locator(".tip-name")).to_have_text("左高杆")
    with mobile.expect_request("**/api/shoot") as request:
        button("出杆").tap()
    data = request.value.post_data_json
    assert (
        0.74 < hypot(data["tipX"], data["tipY"]) <= 0.750001
        and data["balls"] == blocked
    )
    button("回到初始球形").tap()
    expect(button("出杆")).to_be_enabled()
    dialog = open_editor(mobile)
    drag_ball(mobile, dialog, table, blocked[0], (0.40, 0.78), touch=True)
    button("8 号球").tap()
    expect(dialog.locator(".setup-count")).to_contain_text("4 / 9")
    expect(mobile.locator("footer")).to_contain_text("3 颗目标球")
    button("取消").tap()
    expect(button("出杆")).to_be_enabled()
    dialog = open_editor(mobile)
    button("九球开球阵").tap()
    if screenshots:
        mobile.screenshot(path=screenshots / "setup-mobile.png")
    cue = table["presets"]["break"]["balls"][0]
    drag_ball(mobile, dialog, table, cue, (0.30, 0.71), touch=True)
    with mobile.expect_request("**/api/analyze") as edit:
        button("应用球形").tap()
    sent = edit.value.post_data_json
    assert (
        sent["practiceBreak"]
        and abs(sent["balls"][0]["x"] - 0.30) < 0.02
        and abs(sent["balls"][0]["y"] - 0.71) < 0.02
    )
    expect(mobile.locator("footer")).to_contain_text("9 颗目标球")
    assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth")
    mobile.unroute("**/api/table")
    mobile.reload()
    load_preset(mobile, "8 号接 9 号")
    button("自己击球").tap()
    expect(button("出杆")).to_be_enabled()
    if screenshots:
        mobile.screenshot(path=screenshots / "player-mobile.png", full_page=True)
    button("出杆").tap()
    expect(mobile.locator(".log-row")).to_have_count(1, timeout=20000)
    expect(button("出杆")).to_be_enabled()
    button("出杆").tap()
    expect(mobile.locator(".player-panel .empty-advice h3")).to_have_text(
        "清台获胜", timeout=20000
    )
    assert not errors, errors
    mobile.close()
