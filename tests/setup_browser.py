"""Exercise the rack editor and the transition from a break to regular practice."""

import base64

from playwright.sync_api import expect


def screen(table, box, x, y):
    return (
        box["x"] + (60 + x / table["length"] * 920) * box["width"] / 1040,
        box["y"] + (70 + y / table["width"] * 460) * box["height"] / 600,
    )


def open_editor(page):
    page.get_by_role("button", name="摆球设置", exact=True).click()
    dialog = page.get_by_role("dialog", name="摆球设置")
    expect(dialog).to_be_visible()
    return dialog


def load_preset(page, name):
    dialog = open_editor(page)
    dialog.get_by_role("button", name=name, exact=True).click()
    dialog.get_by_role("button", name="应用球形").click()


def drag_ball(page, dialog, table, ball, end, touch=False):
    canvas = dialog.locator(".table-canvas")
    canvas.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    start = screen(table, box, ball["x"], ball["y"])
    stop = screen(table, box, *end)
    if touch:
        session = page.context.new_cdp_session(page)
        for event, pos in [
            ("touchStart", start),
            ("touchMove", stop),
            ("touchEnd", None),
        ]:
            session.send(
                "Input.dispatchTouchEvent",
                {
                    "type": event,
                    "touchPoints": [{"x": pos[0], "y": pos[1]}] if pos else [],
                },
            )
        session.detach()
    else:
        page.mouse.move(*start)
        page.mouse.down()
        page.mouse.move(*stop, steps=6)
        page.mouse.up()


def mark_photo(page, dialog):
    data_url = page.evaluate("""() => {
      const canvas = document.createElement('canvas');
      canvas.width = 400;
      canvas.height = 200;
      return canvas.toDataURL('image/png');
    }""")
    dialog.get_by_role("button", name="图像识别").click()
    dialog.get_by_label("选择台球照片").set_input_files(
        {
            "name": "table.png",
            "mimeType": "image/png",
            "buffer": base64.b64decode(data_url.split(",", 1)[1]),
        }
    )
    photo = dialog.get_by_alt_text("等待标定的台球桌照片")
    expect(photo).to_be_visible()
    box = photo.bounding_box()
    recognize = dialog.get_by_role("button", name="识别并导入")
    expect(recognize).to_be_disabled()
    for x, y in [(0.10, 0.10), (0.90, 0.10), (0.90, 0.90), (0.10, 0.90)]:
        photo.click(position={"x": box["width"] * x, "y": box["height"] * y})
    expect(recognize).to_be_enabled()
    return recognize


def exercise_vision_import(page, table, screenshots):
    route_url = "**/api/vision/recognize"
    dialog = open_editor(page)
    recognize = mark_photo(page, dialog)
    if screenshots:
        page.screenshot(path=screenshots / "setup-vision.png")
    page.route(
        route_url,
        lambda route: route.fulfill(
            status=503,
            json={"detail": "分类器权重不存在，请设置 CUEMASTER_VISION_CLASSIFIER"},
        ),
    )
    with page.expect_response(route_url) as unavailable:
        recognize.click()
    assert unavailable.value.status == 503
    corners = unavailable.value.request.post_data_json["corners"]
    expected_corners = [(40, 20), (360, 20), (360, 180), (40, 180)]
    for point, (x, y) in zip(corners, expected_corners, strict=True):
        assert abs(point["x"] - x) <= 2 and abs(point["y"] - y) <= 2, corners
    expect(dialog.get_by_role("alert")).to_contain_text("分类器权重不存在")
    expect(dialog.locator(".setup-count")).to_contain_text("9 / 9")
    page.unroute(route_url)

    lesson = table["presets"]["lesson"]["balls"]
    recognized = [ball for ball in lesson if ball["id"] != 9]
    payload = {"balls": recognized, "detections": [], "warnings": [], "elapsedMs": 18.4}
    page.route(route_url, lambda route: route.fulfill(json=payload))
    try:
        for apply in [False, True]:
            dialog.get_by_role("button", name="8 号接 9 号", exact=True).click()
            if apply:
                recognize = mark_photo(page, dialog)
            recognize.click()
            expect(dialog.get_by_role("region", name="实物球形识别")).to_have_count(0)
            expect(dialog.locator(".setup-count")).to_contain_text("2 / 9")
            expect(dialog.get_by_role("status")).to_contain_text("未识别到9 号球")
            expect(dialog.get_by_role("status")).to_contain_text("已保留原位置")
            expect(page.locator("footer")).to_contain_text("9 颗目标球")
            if apply:
                with page.expect_response("**/api/analyze", timeout=90000) as analysis:
                    dialog.get_by_role("button", name="应用球形").click()
                assert analysis.value.ok
                assert analysis.value.request.post_data_json == {
                    "balls": lesson,
                    "practiceBreak": False,
                }
                assert analysis.value.json()["choices"]["greedy"]
            else:
                dialog.get_by_role("button", name="取消", exact=True).click()
                expect(dialog).to_have_count(0)
                dialog = open_editor(page)
                expect(dialog.locator(".setup-count")).to_contain_text("9 / 9")
    finally:
        page.unroute(route_url)
    load_preset(page, "九球开球阵")


def exercise_break(page, table, screenshots):
    rack = table["presets"]["break"]["balls"]
    button = lambda name: page.get_by_role("button", name=name, exact=True)
    fire = button("出杆")
    expect(fire).to_be_enabled()
    expect(button("自己击球")).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".board-title h2")).to_have_text("九球开球阵")
    expect(page.locator("footer")).to_contain_text("9 颗目标球")
    expect(page.get_by_label("出杆速度")).to_have_value("3")
    expect(page.locator(".tip-name")).to_have_text("中杆")
    if screenshots:
        screenshots.mkdir(exist_ok=True, parents=True)
        page.screenshot(path=screenshots / "break.png", full_page=True)

    exercise_vision_import(page, table, screenshots)
    expect(fire).to_be_enabled()
    requests = []
    page.on("request", lambda req: requests.append(req))
    dialog = open_editor(page)
    expect(dialog.get_by_role("button", name="9 号球")).to_be_disabled()
    if screenshots:
        page.screenshot(path=screenshots / "setup-desktop.png")
    button("8 号接 9 号").click()
    button("8 号球").click()
    expect(dialog.locator(".setup-count")).to_contain_text("1 / 9")
    expect(page.locator("footer")).to_contain_text("9 颗目标球")
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    dialog = open_editor(page)
    expect(dialog.locator(".setup-count")).to_contain_text("9 / 9")
    drag_ball(page, dialog, table, rack[0], (0.32, 0.54))
    expect(button("九球开球阵")).to_have_attribute("aria-pressed", "true")
    assert not requests
    with page.expect_response("**/api/analyze") as response:
        button("应用球形").click()
    payload = response.value.request.post_data_json
    assert payload["practiceBreak"] and "breakStroke" in response.value.json()
    assert abs(payload["balls"][0]["x"] - 0.32) < 0.01
    expect(fire).to_be_enabled()
    dialog = open_editor(page)
    drag_ball(page, dialog, table, rack[8], (1.80, 0.68))
    expect(button("九球开球阵")).to_have_attribute("aria-pressed", "false")
    with page.expect_response("**/api/analyze") as response:
        button("应用球形").click()
    custom = response.value.request.post_data_json
    assert not custom["practiceBreak"] and len(custom["balls"]) == 10
    assert "breakStroke" not in response.value.json()
    button("回到初始球形").click()
    expect(fire).to_be_enabled()
    assert requests[-1].post_data_json == custom

    dialog = open_editor(page)
    button("8 号接 9 号").click()
    button("8 号球").click()
    button("应用球形").click()
    expect(page.locator("footer")).to_contain_text("1 颗目标球")
    expect(fire).to_be_enabled()
    button("采用教练参数").click()
    fire.click()
    expect(page.locator(".log-row")).to_contain_text("清台获胜", timeout=20000)
    load_preset(page, "九球开球阵")
    expect(fire).to_be_enabled()
    # One request per apply and one separate request for reset. The final 9 ends the rack.
    assert sum(r.url.endswith("/api/analyze") for r in requests) == 5
    power = page.get_by_label("出杆速度")
    power.press("End")
    expect(power).to_have_value("7")
    power.press("Home")
    fire.click()
    retry = button("回到上一步")
    expect(page.get_by_role("button", name="摆自由球继续")).to_be_visible(timeout=20000)
    expect(page.locator(".log-row")).to_contain_text("犯规")
    retry.click()
    expect(page.locator(".log-row")).to_have_count(0)
    expect(power).to_have_value("0.05")
    button("恢复开球参数").click()
    with page.expect_response(
        "**/api/analyze", timeout=30000
    ) as scatter, page.expect_response("**/api/shoot") as shot:
        fire.click()
    result = shot.value.json()
    assert (
        shot.value.request.post_data_json["balls"] == rack
        and shot.value.request.post_data_json["practiceBreak"]
    )
    assert result["first"] == 1 and result["potted"] == []
    assert scatter.value.request.post_data_json == {
        "balls": result["end"],
        "practiceBreak": False,
    }
    attack = scatter.value.json()["choices"]["greedy"]
    replay = page.request.post(
        page.url.rstrip("/") + "/api/shoot",
        data={
            "balls": result["end"],
            "angle": attack["angle"],
            "speed": attack["speed"],
            "tipX": 0,
            "tipY": attack["spin"],
        },
    ).json()
    assert replay["outcome"] in ("continue", "early", "clear")
    assert replay["pockets"][str(attack["target"])] == attack["pocket"]
    expect(page.locator(".log-row")).to_contain_text("开球未进，继续练习")
    expect(fire).to_be_enabled()
    expect(button("采用教练参数")).to_be_enabled()
    prior_angle = page.get_by_label("当前角度").inner_text()
    prior_board = page.locator(".stage .table-canvas").screenshot()
    before = len(requests)
    for close in ["取消", "关闭摆球设置"]:
        open_editor(page)
        button("8 号接 9 号").click()
        button(close).click()
        expect(page.locator(".log-row")).to_contain_text("开球未进，继续练习")
        expect(page.get_by_label("当前角度")).to_have_text(prior_angle)
        assert page.locator(".stage .table-canvas").screenshot() == prior_board
    assert len(requests) == before
