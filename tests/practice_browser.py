"""Practice continuation checks against the real analysis, shoot and replay paths."""

from playwright.sync_api import expect
from setup_browser import load_preset, screen


def exercise_continuation(browser, url, table):
    page = browser.new_page(viewport={"width": 1280, "height": 850})
    page.goto(url)
    load_preset(page, "8 号接 9 号")
    btn = lambda n: page.get_by_role("button", name=n, exact=True)
    expect(btn("自动攻守")).to_have_attribute("aria-pressed", "true")
    btn("防守").click()
    btn("自己击球").click()
    with page.expect_response("**/api/analyze") as following, page.expect_response(
        "**/api/shoot"
    ) as stroke:
        btn("出杆").click()
    result = stroke.value.json()
    assert (
        result["outcome"] == "miss"
        and following.value.request.post_data_json["balls"] == result["end"]
    )
    expect(page.locator(".log-row")).to_contain_text("合法未进球")
    expect(btn("出杆")).to_be_enabled()
    with page.expect_response("**/api/shoot") as next_stroke:
        btn("出杆").click()
    assert next_stroke.value.request.post_data_json["balls"] == result["end"]
    expect(page.locator(".log-row")).to_have_count(2, timeout=20000)
    btn("回到上一步").click()
    held = []
    page.route("**/api/shoot", lambda route: held.append(route))
    with page.expect_request("**/api/shoot"):
        btn("出杆").click()
    btn("回到上一步").click()
    held[0].abort()
    page.unroute("**/api/shoot")
    expect(btn("出杆")).to_be_enabled()
    expect(page.get_by_label("参考策略")).to_have_value("safety")
    expect(page.locator(".log-row")).to_have_count(0)
    page.close()

    for touch in (False, True):
        page = browser.new_page(
            viewport={"width": 390 if touch else 1280, "height": 844},
            has_touch=touch,
            is_mobile=touch,
        )
        x = table["length"] / 2
        spot = table["length"] * 0.75
        layout = [
            dict(id=0, x=x, y=0.27),
            dict(id=8, x=spot, y=table["width"] / 2),
            dict(id=9, x=x, y=0.10),
        ]
        fixture = {
            **table,
            "defaultPreset": "lesson",
            "presets": {
                **table["presets"],
                "lesson": dict(name="犯规练习", balls=layout),
            },
        }
        page.route("**/api/table", lambda route: route.fulfill(json=fixture))
        page.goto(url)
        btn("自己击球").click()
        power = page.locator("#player-power")
        expect(power).to_be_enabled(timeout=20000)
        power.fill("1.55")
        btn("击点回中").click()
        if touch:
            pad = page.locator(".tip-ball")
            pad.scroll_into_view_if_needed()
            t = pad.bounding_box()
            page.touchscreen.tap(t["x"] + t["width"] / 2, t["y"] + t["height"] * 0.25)
        canvas = page.locator(".stage .table-canvas")

        def click_table(x, y):
            canvas.scroll_into_view_if_needed()
            pt = screen(table, canvas.bounding_box(), x, y)
            if touch:
                page.touchscreen.tap(*pt)
            else:
                page.mouse.click(*pt)

        click_table(x, 0.06)
        with page.expect_response("**/api/shoot") as returned:
            btn("出杆").click()
        foul = returned.value.json()
        assert foul["outcome"] == "foul" and 9 in foul["potted"]
        assert (0 in foul["potted"]) == touch
        hand = btn("摆自由球继续")
        expect(hand).to_be_visible(timeout=20000)
        expect(page.locator(".log-row")).to_contain_text(foul["reason"])
        hand.click()
        fixed = [b for b in foul["ballInHand"] if b["id"]]
        eight = next(b for b in fixed if b["id"] == 8)
        click_table(eight["x"], eight["y"])
        confirm = btn("确认母球位置")
        expect(confirm).to_be_disabled()
        if touch:
            click_table(0.40, 0.66)
        else:
            box = canvas.bounding_box()
            cue = foul["ballInHand"][0]
            page.mouse.move(*screen(table, box, cue["x"], cue["y"]))
            page.mouse.down()
            page.mouse.move(*screen(table, box, 0.40, 0.66), steps=6)
            page.mouse.up()
        with page.expect_response("**/api/analyze") as resumed:
            confirm.click()
        balls = resumed.value.request.post_data_json["balls"]
        assert [
            b for b in balls if b["id"]
        ] == fixed and not resumed.value.request.post_data_json["practiceBreak"]
        assert abs(balls[0]["x"] - 0.40) < 0.012 and abs(balls[0]["y"] - 0.66) < 0.012
        expect(btn("出杆")).to_be_enabled(timeout=20000)
        with page.expect_response("**/api/analyze") as previous:
            btn("回到上一步").click()
        assert previous.value.request.post_data_json["balls"] == layout
        expect(page.locator(".log-row")).to_have_count(0)
        page.close()
