"""Exercise the deployed public app after a merge, using only example transactions."""

import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright

from release import build_id


APP_URL = os.environ.get("PORTFOLIO_APP_URL", "https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/")


def live_frame(page):
    expected = f"App build {build_id()}"
    last_seen = "No version reported"
    page.goto(APP_URL, wait_until="domcontentloaded", timeout=90_000)
    deadline = time.monotonic() + 300
    refresh_at = time.monotonic() + 40
    woke = False
    while time.monotonic() < deadline:
        for frame in page.frames:
            if frame.get_by_role("button", name="Try the offline statement demo").count():
                if frame.get_by_text(expected, exact=True).count():
                    print(f"Deployment matched {expected}", flush=True)
                    return frame
                labels = frame.get_by_text(re.compile("^App build ")).all_text_contents()
                if labels:
                    last_seen = labels[0]
            wake = frame.get_by_role("button", name="Yes, get this app back up!")
            if not woke and wake.count() and wake.is_visible():
                wake.click()
                woke = True
            if time.monotonic() >= refresh_at and frame.get_by_role("heading", name="Portfolio Visualizer").count():
                page.reload(wait_until="domcontentloaded")
                refresh_at = time.monotonic() + 40
                break
        page.wait_for_timeout(1500)
    raise AssertionError(f"After five minutes, expected {expected} at {APP_URL}. Last observed {last_seen}.")


def wait_for_render(frame):
    # Streamlit paints controls progressively. Do not edit or replace an
    # upload while the previous workspace is still finishing its rerun.
    expect(frame.get_by_role("button", name="Stop", exact=True)).to_be_hidden(timeout=30_000)


def replay(frame, original, skip, start, end, initial, rate, *, name, report="USD", compare_currencies=False):
    from projects import duplicate_log, save_project
    variant = duplicate_log(original)
    variant.loc[skip - 1, "Skip"] = True
    settings = dict(start_date=start, end_date=end, benchmark="SPY", cash_rate=rate, starting_cash=initial,
                    account_currency="USD", report_currency=report, currency_overrides="",
                    compare_currencies=compare_currencies)
    blob = save_project(original, variant, settings)
    wait_for_render(frame)
    uploader = frame.locator('[data-testid="stFileUploader"]').filter(has_text="Saved comparison JSON")
    if not uploader.is_visible():
        frame.get_by_text("Save and reopen comparisons", exact=True).click()
    open_button = frame.get_by_role("button", name=f"Open {name}.json", exact=True)
    uploader.locator('input[type=file]').set_input_files(
        {"name": f"{name}.json", "mimeType": "application/json", "buffer": blob})
    expect(uploader.get_by_text(f"{name}.json", exact=True)).to_be_visible(timeout=20_000)
    try:
        expect(open_button).to_be_enabled(timeout=20_000)
    except AssertionError:
        print(f"After selecting {name}.json: {frame.locator('body').inner_text()[:3000]}", flush=True)
        raise
    open_button.click()
    try:
        expect(frame.get_by_text(f"Last opened {name}.json", exact=True)).to_be_attached(timeout=12_000)
    except AssertionError:
        print(f"Interface after opening {name}.json:\n{frame.locator('body').inner_text()[:8000]}", flush=True)
        raise
    comparison = frame.get_by_text(re.compile("^Scenario minus original:"))
    expect(comparison).to_have_count(0, timeout=20_000)
    run = frame.get_by_role("button", name="Run analysis", exact=True)
    for attempt in range(2):
        run.click()
        try:
            expect(comparison).to_be_visible(timeout=45_000)
            break
        except AssertionError:
            if attempt or not frame.get_by_text(re.compile("Yahoo Finance|automatic retry")).count():
                print(frame.locator('[data-testid="stAlert"]').all_text_contents(), flush=True)
                raise
    expect(frame.get_by_role("heading", name="Account value and investment gain")).to_be_visible()
    chart = frame.locator("canvas.marks, svg.marks").first
    expect(chart).to_be_visible(timeout=25_000)
    expect(frame.get_by_role("heading", name="Exports")).to_be_visible(timeout=30_000)
    wait_for_render(frame)
    return comparison.inner_text()


def check_insights(frame):
    card = frame.get_by_role("region", name="Portfolio insights")
    expect(card.get_by_role("heading", name="Portfolio insights")).to_be_visible()
    expect(card).to_contain_text("67.50 USD gain")
    expect(card).to_contain_text("6.75%")
    expect(card).to_contain_text("recovered by 11 Jul 2024")
    expect(card).to_contain_text("Line 5 · 8 Jul 2024 · Sell 2 DEMO")
    expect(card).to_contain_text("21.00 USD more")
    expect(card).to_contain_text("4.75% instead of 2.27%")
    toggle = frame.get_by_text("How these insights were calculated", exact=True)
    toggle.click()
    expect(frame.get_by_text(re.compile("3 of 4 trades qualified"))).to_be_visible()
    expect(frame.get_by_text(re.compile("Change before direct fees 20.00 USD, fees saved 1.00 USD"))).to_be_visible()
    expect(frame.get_by_role("button", name="Download insights")).to_be_visible()
    toggle.click()
    print("Original gain, recovery, largest trade, drawdown comparison and supporting values passed.", flush=True)
    return card.inner_text()


def select_radio(frame, name):
    # Streamlit paints the clickable label over the underlying radio input.
    option = frame.get_by_role("radio", name=name, exact=True)
    frame.locator("label").filter(has=option).click()
    expect(option).to_be_checked()


def check_attribution(frame):
    chart = frame.get_by_role("region", name="Contribution breakdown")
    for value in ("+67.50 USD", "+6.75%", "DEMO.IS", "+60.00", "+10.50", "-0.30 pp"):
        expect_report(chart, value)
    select_radio(frame, "By source")
    for value in ("Share prices", "+70.50", "+7.05 pp", "Currency moves", "Cash income", "-3.00"):
        expect_report(chart, value)
    select_radio(frame, "What-if")
    for value in ("+88.50 USD", "+8.85%", "-2.00"):
        expect_report(chart, value)
    select_radio(frame, "Difference")
    for value in ("+21.00 USD", "+2.10 pp", "+20.00", "+1.00"):
        expect_report(chart, value)
    expect(frame.get_by_role("button", name="Attribution CSV")).to_be_visible()
    select_radio(frame, "Original")
    expect_report(chart, "+67.50 USD")
    select_radio(frame, "By holding")
    expect_report(chart, "DEMO.IS")
    print("Attribution by holding and source passed for the original, what-if and difference.", flush=True)


def expect_report(report, value, *, timeout=10_000):
    # While Streamlit changes views it can briefly show both the old and new
    # region. A one-element list waits for the new text AND exactly one report.
    expect(report).to_have_text([re.compile(re.escape(value))], timeout=timeout)


def check_risk(frame):
    chart = frame.get_by_role("region", name="Risk breakdown")
    for value in ("36.39%", "63.61%", "22.48%", "61.78%", "1.89"):
        expect_report(chart, value)
    select_radio(frame, "Correlations")
    for value in ("-0.08", "8 shared returns", "Short sample"):
        expect_report(chart, value)
    select_radio(frame, "Stress tests")
    for value in ("8 Jul 2024 – 9 Jul 2024", "-12.49 USD", "-1.17%", "-1.12%"):
        expect_report(chart, value)
    select_radio(frame, "Recoveries")
    for value in ("-2.27%", "1 day", "3 days", "11 Jul 2024"):
        expect_report(chart, value)
    toggle = frame.get_by_text("Use what-if history", exact=True)
    toggle.click()
    expect_report(chart, "-4.75%")
    select_radio(frame, "Concentration")
    expect_report(chart, "44.10%")
    toggle.click()
    expect_report(chart, "22.48%")
    details = frame.get_by_text("Risk details and CSV", exact=True)
    details.click()
    expect(frame.get_by_role("button", name="Risk CSV", exact=True)).to_be_visible()
    details.click()
    print("Concentration, shared returns, stress windows, recoveries, what-if switch and risk CSV passed.", flush=True)


def check_behavior(frame):
    report = frame.get_by_role("region", name="Trading behavior")
    for value in ("DEMO", "100.00", "110.00", "116.00", "+10.00%", "+5.45%", "15 Jul 2024", "One sale"):
        expect_report(report, value)
    select_radio(frame, "Below cost")
    for value in ("1 period below average entry", "-2.00%", "11 Jul 2024", "6 days"):
        expect_report(report, value)
    select_radio(frame, "Trading pace")
    for value in ("4 fills across 4 trading days", "Buy → Sell, 6 days apart", "3.00 USD"):
        expect_report(report, value)
    details = frame.get_by_text("Behavior details and CSV", exact=True)
    details.click()
    expect(frame.get_by_role("button", name="Behavior CSV", exact=True)).to_be_visible()
    details.click()
    toggle = frame.get_by_text("Use what-if trades", exact=True)
    toggle.click()
    expect_report(report, "3 fills across 3 trading days")
    expect_report(report, "2.00 USD")
    select_radio(frame, "Sale timing")
    expect_report(report, "No sales in this window")
    toggle.click()
    expect_report(report, "+5.45%")
    print("Sale timing, periods below cost, trading pace, what-if history and Behavior CSV passed.", flush=True)


def check_mobile(frame, page):
    """Exercise the compact layouts and motion preference in the sample account."""
    player = frame.get_by_role("region", name="Portfolio replay")
    shortcut = frame.get_by_role("link", name="Replay", exact=True)
    expect(shortcut).to_have_attribute("href", "#portfolio-replay")
    page.emulate_media(reduced_motion="reduce")
    try:
        for width in (390, 320):
            page.set_viewport_size({"width": width, "height": 844})
            chart = player.get_by_role("img", name="Portfolio history")
            expect(chart).to_have_css("height", "188px")
            expect(player).to_have_css("animation-name", "none")
            expect(player.get_by_role("button", name="Play")).to_have_css("transition-duration", "0s")
            metrics = frame.locator('[data-testid="stMetric"]')
            expect(metrics).to_have_count(4)
            # Read every card in the same frame, even during a Streamlit layout transition.
            boxes = metrics.evaluate_all("cards => cards.map(card => card.getBoundingClientRect().toJSON())")
            sound = frame.get_by_role("button", name="Interface sounds").bounding_box()
            brand = frame.get_by_role("heading", name="Portfolio Visualizer").bounding_box()
            print(f"Mobile {width}px, cards {boxes}, header {brand}, sound {sound}", flush=True)
            assert abs(boxes[0]["y"] - boxes[1]["y"]) < 2 and boxes[1]["x"] > boxes[0]["x"]
            assert abs(boxes[2]["y"] - boxes[3]["y"]) < 2 and boxes[2]["y"] > boxes[0]["y"]
            assert abs(sound["y"] - brand["y"]) < 30 and sound["x"] + sound["width"] <= width
            assert chart.bounding_box()["width"] >= width - 115
            assert player.get_by_role("list", name="Closing holdings").bounding_box()["y"] > chart.bounding_box()["y"] + 188
            assert player.get_by_role("slider").bounding_box()["width"] >= width - 115
            for name in ("Previous activity", "Play", "Next activity"):
                control = player.get_by_role("button", name=name).bounding_box()
                assert control["width"] >= 44 and control["height"] >= 44, (name, control)
            assert frame.locator('[data-testid="stMain"]').evaluate("el => el.scrollWidth <= el.clientWidth + 1")
            frame.get_by_role("link", name="Insights", exact=True).click()
            insights = frame.get_by_role("region", name="Portfolio insights")
            expect(insights.get_by_role("heading", name="Portfolio insights")).to_be_in_viewport()
            assert insights.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
            frame.get_by_role("link", name="Attribution", exact=True).click()
            expect(frame.get_by_role("heading", name="Performance attribution", exact=True)).to_be_in_viewport()
            attribution = frame.get_by_role("region", name="Contribution breakdown")
            assert attribution.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
            frame.get_by_role("link", name="Risk", exact=True).click()
            expect(frame.get_by_role("heading", name="Risk intelligence", exact=True)).to_be_in_viewport()
            risk = frame.get_by_role("region", name="Risk breakdown")
            assert risk.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
            options = frame.get_by_role("radio", name=re.compile("^(Concentration|Correlations|Stress tests|Recoveries)$"))
            labels = frame.locator("label").filter(has=options)
            expect(labels).to_have_count(4)
            boxes = labels.evaluate_all("els => els.map(el => el.getBoundingClientRect().toJSON())")
            assert all(box["height"] >= 44 for box in boxes), boxes
            assert abs(boxes[0]["y"] - boxes[1]["y"]) < 2 and boxes[2]["y"] > boxes[0]["y"], boxes
            assert abs(boxes[2]["y"] - boxes[3]["y"]) < 2, boxes
            select_radio(frame, "Recoveries")
            expect_report(risk, "Recovery from low")
            assert risk.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
            select_radio(frame, "Concentration")
            expect_report(risk, "22.48%")
            frame.get_by_role("link", name="Behavior", exact=True).click()
            expect(frame.get_by_role("heading", name="Investor behavior", exact=True)).to_be_in_viewport()
            behavior = frame.get_by_role("region", name="Trading behavior")
            expect_report(behavior, "+5.45%")
            assert behavior.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
            select_radio(frame, "Trading pace")
            expect_report(behavior, "4 fills")
            assert behavior.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
            select_radio(frame, "Sale timing")
            expect_report(behavior, "+5.45%")
            frame.get_by_role("link", name="What-If Lab", exact=True).click()
            expect(frame.get_by_role("heading", name="Advanced What-If Lab")).to_be_in_viewport()
            assert frame.get_by_role("button", name="Run experiment").bounding_box()["height"] >= 44
            shortcut.click()
            expect(player.get_by_role("heading", name="Portfolio replay")).to_be_in_viewport()
    finally:
        page.emulate_media(reduced_motion="no-preference")
        page.set_viewport_size({"width": 1440, "height": 1050})
    print("Mobile layout, replay shortcut, touch targets and reduced motion passed.", flush=True)


def check_player(frame, page):
    player = frame.get_by_role("region", name="Portfolio replay")
    slider = player.get_by_role("slider", name="Valuation date")
    holdings = player.get_by_role("list", name="Closing holdings")

    def button(name):
        return player.get_by_role("button", name=name, exact=True)

    expect(holdings).to_contain_text("679.00")
    button("What-if").click()
    expect(holdings).to_contain_text("460.00")
    button("Original").click()
    button("Play").click()
    button("Pause").click()
    slider.press("Home")
    expect(holdings).to_contain_text("599.00")
    expect(player.get_by_text("Deposit 1,000.00 USD", exact=True)).to_be_visible()
    button("Preview without this trade").click()
    expect(player.get_by_text("Cannot skip line 3")).to_be_visible(timeout=15_000)
    expect(player.get_by_text(re.compile("insufficient cash or shares"))).to_be_visible()
    button("Clear preview").click()
    expect(button("Clear preview")).to_be_hidden(timeout=15_000)
    # Select the July 10 purchase via its marker and compare without changing the July 8 scenario.
    chart = player.get_by_role("img", name="Portfolio history")
    chart.locator("g.marker").filter(has_text="Buy 5 DEMO.IS").click()
    expect(holdings).to_contain_text("143.55")
    button("Previous activity").click()
    expect(player.get_by_text("Sell 2 DEMO at 110 USD", exact=True)).to_be_visible()
    button("Next activity").click()
    button("Preview without this trade").click()
    expect(player.get_by_text(re.compile("^Ending balance change -1.00 USD"))).to_be_visible(timeout=15_000)
    expect(holdings).to_contain_text("727.50")
    expect(frame.get_by_text("+21.00 USD", exact=True)).to_be_visible()
    button("Clear preview").click()
    expect(button("What-if")).to_be_visible(timeout=15_000)
    expect(holdings).to_contain_text("679.00")
    print("Playback, holdings, markers, invalid trade and independent preview passed.", flush=True)


def run_experiment(frame):
    # Switching experiments can briefly leave both the old and the new button in the fragment.
    run = frame.get_by_role("button", name="Run experiment")
    wait_for_render(frame)
    expect(run).to_have_count(1, timeout=15_000)
    expect(run).to_be_enabled()
    run.click()


def check_lab(frame, page):
    result = frame.get_by_role("region", name="Experiment result")
    history = frame.get_by_role("region", name="Recent experiments")
    run_experiment(frame)
    expect(result).to_contain_text("-12.00 USD", timeout=15_000)
    expect(result).to_contain_text("2.30% vs 2.27%")
    frame.get_by_text("Change size", exact=True).click()
    expect(frame.get_by_role("spinbutton", name="New share count")).to_be_visible()
    run_experiment(frame)
    expect(result).to_contain_text("+10.00 USD", timeout=15_000)
    expect(history).to_contain_text("1,055.50")
    expect(history).to_contain_text("1,077.50")
    expect(frame.get_by_role("button", name="Download experiments")).to_be_visible()
    page.set_viewport_size({"width": 320, "height": 844})
    try:
        for section in (result, history):
            assert section.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
        frame.get_by_text("Hold instead", exact=True).click()
        expect(frame.get_by_text(re.compile("^Keep the shares by skipping"))).to_be_visible()
        run_experiment(frame)
        expect(result).to_contain_text("+21.00 USD", timeout=15_000)
        expect(result).to_contain_text("4.75% vs 2.27%")
    finally:
        page.set_viewport_size({"width": 1440, "height": 1050})
    frame.get_by_role("button", name="Clear experiments").click()
    expect(history).to_have_count(0)
    expect(result).to_have_count(0)
    expect(frame.get_by_text("+21.00 USD", exact=True)).to_be_visible()
    print("What-If Lab timing, size, hold, mobile results, history and independent reset passed.", flush=True)


def check_login(frame, page):
    """Stop at the real sign-in page. No account, credentials or project are used."""
    panel = frame.get_by_role("region", name="Personal portfolios")
    toggle = panel.get_by_role("button", name=re.compile("^My portfolios"))
    expect(toggle).to_contain_text("Guest")
    expect(toggle).to_have_attribute("aria-expanded", "false")
    if "--monitor" in sys.argv:
        return
    toggle.click()
    sign_in = panel.get_by_role("button", name="Sign in with Puter", exact=True)
    expect(sign_in).to_be_enabled(timeout=25_000)
    with page.expect_popup(timeout=15_000) as opened:
        sign_in.click()
    popup = opened.value
    try:
        popup.wait_for_url(re.compile(r"^https://puter\.com/action/sign-in\?"), wait_until="domcontentloaded", timeout=30_000)
    finally:
        popup.close()
    expect(panel).to_contain_text("Sign-in cancelled", timeout=10_000)
    toggle.click()
    print("Personal portfolios, Puter sign-in window and guest cancellation passed.", flush=True)


def check_test_storage(context):
    """Two isolated Streamlit sessions share only the fictional provider's ciphertext."""
    phrase = "Only fictional test data"

    def session(query):
        tab = context.new_page()
        tab.goto(APP_URL.rstrip("/") + "/?storage=test" + query)
        expect(tab.get_by_text("Fictional storage for browser tests", exact=True)).to_be_visible()
        panel = tab.get_by_role("region", name="Personal portfolios")
        panel.get_by_role("button", name=re.compile("^My portfolios")).click()
        panel.get_by_role("button", name="Sign in with Puter", exact=True).click()
        expect(panel).to_contain_text("Signed in as Demo investor")
        return tab, panel

    first, desktop = session("&demo=statement")
    desktop.get_by_label("Portfolio passphrase", exact=True).fill(phrase)
    desktop.get_by_label("Confirm passphrase").fill(phrase)
    desktop.get_by_role("button", name="Set passphrase").click()
    desktop.get_by_label("Portfolio name").fill("July statement")
    desktop.get_by_role("button", name="Save a copy").click()
    expect(desktop).to_contain_text("Encrypted copy saved", timeout=15_000)
    expect(desktop).to_contain_text("Saved copies · 1")
    first.get_by_text("Transaction log", exact=True).click()
    expect(desktop).to_contain_text("Run the analysis with your current inputs", timeout=15_000)
    first.get_by_role("button", name="Run analysis", exact=True).click()
    expect(desktop).to_contain_text("Save this transaction log", timeout=30_000)
    desktop.get_by_label("Portfolio name").fill("Tech growth")
    desktop.get_by_role("button", name="Save a copy").click()
    expect(desktop).to_contain_text("Saved copies · 2", timeout=30_000)
    first.close()

    second, phone = session("")
    second.set_viewport_size({"width": 320, "height": 844})
    expect(phone).to_contain_text("Locked")
    expect(phone).not_to_contain_text("July statement")
    phone.get_by_label("Portfolio passphrase").fill("Incorrect test phrase")
    phone.get_by_role("button", name="Unlock portfolios").click()
    expect(phone).to_contain_text("Couldn’t unlock")
    phone.get_by_label("Portfolio passphrase").fill(phrase)
    phone.get_by_role("button", name="Unlock portfolios").click()
    expect(phone).to_contain_text("Saved copies · 2")
    assert phone.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    for index in (0, 1):
        phone.get_by_label("Choose a copy").select_option(index=index)
        phone.get_by_role("button", name="Open copy").click()
        phone.get_by_role("button", name="Open portfolio").click()
        if index == 0:
            expect(second.get_by_text(re.compile("^Offline prices through"))).to_be_visible(timeout=20_000)
            expect(second.get_by_role("heading", name="Exports")).to_be_visible(timeout=30_000)
        else:
            expect(second.get_by_text("+21.00 USD", exact=True)).to_be_visible(timeout=15_000)
            expect(second.get_by_text(re.compile("^This saved project uses fictional activity"))).to_be_visible()
        toggle = phone.get_by_role("button", name=re.compile("^My portfolios"))
        expect(toggle).to_have_attribute("aria-expanded", "false", timeout=20_000)
        toggle.click()
    phone.get_by_role("button", name="Delete copy").click()
    phone.get_by_role("button", name="Cancel").click()
    expect(phone).to_contain_text("Saved copies · 2")
    phone.get_by_role("button", name="Delete copy").click()
    phone.get_by_role("button", name="Delete this copy").click()
    expect(phone).to_contain_text("Saved copies · 1")
    phone.get_by_role("button", name="Sign out", exact=True).click()
    phone.get_by_role("button", name="Sign out and clear").click()
    expect(second.get_by_role("button", name="Build a portfolio")).to_be_visible(timeout=10_000)
    expect(phone).to_contain_text("Guest")
    expect(phone).not_to_contain_text("Tech growth")
    second.close()
    print("Two-session encrypted saves, locked library, both offline restores, deletion and sign-out passed.", flush=True)


def check_imports(page):
    """Use fictional data only, from upload to a reconciled statement on a phone."""
    frame = live_frame(page)
    frame.get_by_role("button", name="Import broker CSV").click()
    field = frame.locator('[data-testid="stFileUploader"]').filter(has_text="Broker activity CSV")
    expect(field).to_be_visible()
    profile = frame.get_by_role("region", name="Detected format")
    for filename, name in (("flex.csv", "Interactive Brokers Flex"), ("trading212.csv", "Trading 212 Invest")):
        wait_for_render(frame)
        field.locator("input[type=file]").set_input_files(str(Path(__file__).parents[1] / "examples" / "broker" / filename))
        expect_report(profile, name, timeout=15_000)
        expect(frame.get_by_role("button", name="Download converted activity")).to_be_visible()
    wait_for_render(frame)
    frame.get_by_text("Try a sample import", exact=True).click()
    expect_report(profile, "Spreadsheet", timeout=15_000)
    expect(frame.get_by_text("Repeated execution IDs", exact=True)).to_be_visible()
    expect(frame.get_by_role("button", name="Download converted activity")).to_have_count(0)
    page.set_viewport_size({"width": 320, "height": 844})
    assert profile.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    frame.get_by_text("Exclude repeated line 7", exact=True).click()
    expect(frame.get_by_text("Excluded source lines · 7", exact=True)).to_be_visible()
    frame.get_by_text("Use this activity for the replay", exact=True).click()
    expect(frame.get_by_text("3 of 4 required closes supplied", exact=True)).to_be_visible()
    expect(frame.get_by_role("button", name="Download price worksheet")).to_be_visible()
    price = frame.get_by_role("spinbutton", name="DEMO · 2024-07-08 · Close (USD)")
    price.fill("111")
    price.press("Enter")
    expect(price).to_have_value(re.compile(r"^111(\.0+)?$"))
    wait_for_render(frame)
    frame.get_by_role("button", name="Apply entered prices").click()
    expect(frame.get_by_text("4 of 4 required closes supplied", exact=True)).to_be_visible(timeout=20_000)
    expect(frame.get_by_role("button", name="Download completed closes")).to_be_visible()
    expect(frame.get_by_text("Original cash and all share quantities match the closing statement.")).to_be_visible()
    expect(frame.get_by_role("button", name="Save offline project")).to_be_visible()
    print("Flex and Trading 212 detection, duplicate review, missing price repair and statement reconciliation passed.", flush=True)


def check_income(page):
    """The same payment can have different effects depending on dividend eligibility."""
    frame = live_frame(page)
    frame.get_by_role("button", name="Try the offline statement demo").click()
    expect(frame.get_by_text("Original cash and all share quantities match the closing statement.")).to_be_visible()
    wait_for_render(frame)
    select_radio(frame, "Income example")
    card = frame.get_by_role("region", name="Statement income")
    expect_report(card, "2 → 4 eligible shares")
    expect_report(card, "+2.00 USD")
    expect_report(card, "1.50 USD")
    expect(frame.get_by_text("+23.00 USD", exact=True)).to_be_visible()
    wait_for_render(frame)
    page.set_viewport_size({"width": 320, "height": 844})
    select_radio(frame, "July 5")
    expect_report(card, "4 → 4 eligible shares")
    expect_report(card, "+0.00 USD")
    expect(frame.get_by_text("+21.00 USD", exact=True)).to_be_visible()
    wait_for_render(frame)
    assert card.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    select_radio(frame, "Unknown")
    expect(frame.get_by_text(re.compile("^Line 7 · Missing ex-date"))).to_be_visible()
    expect(frame.get_by_role("button", name="Download income CSV")).to_be_visible()
    expect(frame.get_by_text("Estimated change in ending balance", exact=True)).to_be_visible()
    print("Income example passed. July 9 +23 USD, July 5 +21 USD, unknown ex-date flagged on mobile.", flush=True)


def check_international(page):
    frame = live_frame(page)
    frame.get_by_role("button", name="Try the international example", exact=True).click()
    card = frame.get_by_role("region", name="Currency comparison")
    expect_report(card, "+15.50%", timeout=30_000)
    for value in ("+5.00%", "+10.25%", "-0.83%", "8,925.00 CHF", "10,500.00 USD"):
        expect_report(card, value)
    expect(frame.get_by_role("heading", name="Exports", exact=True)).to_be_visible(timeout=30_000)
    wait_for_render(frame)
    page.set_viewport_size({"width": 320, "height": 844})
    expect(card).to_be_visible()
    assert card.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    frame.get_by_text("Exchange rates and currency details", exact=True).click()
    expect(frame.get_by_role("button", name="Download currency comparison")).to_be_visible()
    print("International example passed. USD +5.00%, TRY +15.50%, EUR +10.25%, CHF -0.83%, mobile and export.", flush=True)


def check_purchasing_power(page):
    """Exercise the full monthly calculation, an independent price series and the gold view."""
    frame = live_frame(page)
    frame.get_by_role("button", name="Try the purchasing power example", exact=True).click()
    card = frame.get_by_role("region", name="Purchasing power comparison")
    expect_report(card, "-9.96%", timeout=30_000)
    for value in ("+30.00%", "+44.38%", "90,040.94 TRY"):
        expect_report(card, value)
    expect(frame.get_by_role("heading", name="Exports", exact=True)).to_be_visible(timeout=30_000)
    wait_for_render(frame)
    frame.get_by_text("Inflation and gold data", exact=True).click()
    field = frame.locator('[data-testid="stFileUploader"]').filter(has_text="Custom monthly prices CSV")
    field.locator("input[type=file]").set_input_files(
        {"name": "fictional.csv", "mimeType": "text/csv", "buffer": b"Month,TRY\n2023-12,100\n2024-12,125\n"})
    expect_report(card, "+4.00%", timeout=25_000)
    expect_report(card, "+25.00%")
    wait_for_render(frame)
    page.set_viewport_size({"width": 320, "height": 844})
    frame.get_by_role("combobox", name="Measure purchasing power in").click()
    frame.get_by_text("Gold · grams", exact=True).click()
    expect_report(card, "-14.75%", timeout=25_000)
    expect_report(card, "43.63 g")
    wait_for_render(frame)
    assert card.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    # The old CPI panel can remain mounted while the new gold chart renders.
    details = frame.get_by_text("Compare results and check the calculation", exact=True)
    expect(details).to_have_count(1, timeout=30_000)
    details.click()
    expect(frame.get_by_role("button", name="Download purchasing power CSV")).to_be_visible(timeout=20_000)
    print("Purchasing power passed. TRY +30.00%, real -9.96%, custom +4.00%, gold -14.75%, mobile and export.", flush=True)


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", executable_path=os.getenv("PORTFOLIO_BROWSER_EXECUTABLE"))
        page = browser.new_page(viewport={"width": 1440, "height": 1050})
        frame = live_frame(page)
        expect(frame.get_by_role("button", name="Build a portfolio")).to_be_visible()
        expect(frame.get_by_role("button", name="Import broker CSV")).to_be_visible()
        expect(frame.get_by_text("Open a saved project", exact=True)).to_be_visible()
        expect(frame.locator("canvas.marks, svg.marks").first).to_be_visible(timeout=20_000)
        check_login(frame, page)
        imports = browser.new_page(viewport={"width": 1440, "height": 1050})
        try:
            check_imports(imports)
        finally:
            imports.close()
        income = browser.new_page(viewport={"width": 1440, "height": 1050})
        try:
            check_income(income)
        finally:
            income.close()
        international = browser.new_page(viewport={"width": 1440, "height": 1050})
        try:
            check_international(international)
        finally:
            international.close()
        purchasing = browser.new_page(viewport={"width": 1440, "height": 1050})
        try:
            check_purchasing_power(purchasing)
        finally:
            purchasing.close()
        if urlparse(APP_URL).hostname in ("localhost", "127.0.0.1") and "--monitor" not in sys.argv:
            # A context created by browser.new_page() is restricted to its one tab.
            storage_context = browser.new_context(viewport={"width": 1440, "height": 1050})
            try:
                check_test_storage(storage_context)
            finally:
                storage_context.close()
        sounds = frame.get_by_role("button", name="Interface sounds")
        expect(sounds).to_have_attribute("aria-pressed", "false")
        sounds.click()
        expect(sounds).to_have_attribute("aria-pressed", "true")
        frame.get_by_role("button", name="Try the offline statement demo").click()
        expect(frame.get_by_text("Original cash and all share quantities match the closing statement.")).to_be_visible()
        expect(frame.get_by_text("+21.00 USD", exact=True)).to_be_visible()
        drawdown = frame.locator('[data-testid="stMetric"]').filter(has_text="Change in worst drawdown")
        expect(drawdown.get_by_text("-2.48 pp", exact=True)).to_be_visible()
        expect(frame.get_by_text(re.compile(r"Change before fees .*20\.00 USD .*Fees saved 1\.00 USD"))).to_be_visible()
        expect(frame.get_by_text(re.compile(r"Largest opportunity cost .*Line 5 .*21\.00 USD"))).to_be_visible()
        expect(frame.get_by_text(re.compile("^XIRR is your annualized"))).to_be_visible()
        expect(frame.get_by_role("button", name="Save offline project")).to_be_visible()
        expect(frame.get_by_role("link", name="Trade ranking")).to_have_attribute("href", "#decision-impact")
        expect(frame.get_by_text("Broker CSV", exact=True)).to_be_visible()
        expect(sounds).to_have_attribute("aria-pressed", "true")
        sounds.click()
        expect(sounds).to_have_attribute("aria-pressed", "false")
        print("Default silence, opt-in across navigation and mute passed.", flush=True)
        check_mobile(frame, page)
        check_attribution(frame)
        check_risk(frame)
        check_behavior(frame)
        original_insights = check_insights(frame)
        check_player(frame, page)
        check_lab(frame, page)
        print("Offline sale explained by 20.00 USD before fees and 1.00 USD saved, with -2.48 pp drawdown change.", flush=True)
        frame.get_by_role("button", name="Jul 04 · Buy 10 DEMO.IS").click()
        expect(frame.get_by_text("-8.50 USD", exact=True)).to_be_visible(timeout=15_000)
        wait_for_render(frame)
        expect(frame.get_by_role("region", name="Portfolio insights")).to_have_text(original_insights, use_inner_text=True)
        frame.get_by_role("button", name="Jul 08 · Sell 2 DEMO").click()
        expect(frame.get_by_text("+21.00 USD", exact=True)).to_be_visible(timeout=15_000)
        wait_for_render(frame)
        print("Home chart, import and setup paths present. Demo trade switches passed.", flush=True)
        if "--monitor" in sys.argv:
            browser.close()
            return
        from merhaba import EXAMPLES, table
        frame.get_by_text("Home", exact=True).click()
        frame.get_by_role("button", name="Build a portfolio").click()
        frame.get_by_role("spinbutton", name="Starting amount").fill("750")
        frame.get_by_placeholder("AAPL, THYAO.IS").fill("AAPL, THYAO.IS")
        frame.get_by_placeholder("50, 30").fill("50, 30")
        frame.get_by_role("button", name="Create portfolio").click()
        expect(frame.get_by_role("spinbutton", name="Starting cash")).to_have_value("750.00", timeout=15_000)
        expect(frame.get_by_role("button", name="Run analysis", exact=True)).to_be_enabled()
        print("Guided creation populated a mixed-market log with 750 USD.", flush=True)
        page.set_viewport_size({"width": 390, "height": 844})
        frame.get_by_text("Add a transaction", exact=True).click()
        frame.get_by_role("textbox", name="Tickers to buy").fill("AAPL")
        frame.get_by_role("textbox", name="Buy percentages").fill("20")
        frame.get_by_role("button", name="Add to log", exact=True).click()
        expect(frame.get_by_text(re.compile("^Buy added for "))).to_be_visible(timeout=15_000)
        wait_for_render(frame)
        page.set_viewport_size({"width": 1440, "height": 1050})
        print("Phone form appended a validated purchase.", flush=True)
        cash = table([("2024-03-04", "Initial", "", "", ""),
                      ("2024-03-05", "Deposit", "", "", ""),
                      ("2024-03-06", "Fee", "", "", "")])
        cash.loc[1, "Amount"] = "100"
        cash.loc[2, "Amount"] = "10"
        result = replay(frame, cash, 3, date(2024,3,4), date(2024,3,6), 1000, 0, name="cash")
        assert "+0.91" in result, result
        report = frame.get_by_role("region", name="Portfolio insights")
        expect(report).to_contain_text("10.00 USD loss")
        expect(report).to_contain_text("No trades to compare")
        attribution = frame.get_by_role("region", name="Contribution breakdown")
        expect(attribution).to_contain_text("-10.00 USD")
        expect(attribution).to_contain_text("-0.91%")
        risk = frame.get_by_role("region", name="Risk breakdown")
        expect(risk).to_contain_text("entirely in cash")
        behavior = frame.get_by_role("region", name="Trading behavior")
        expect(behavior).to_contain_text("No trades or below-cost periods")
        expect(frame.get_by_role("button", name="Run experiment")).to_have_count(0)
        print("Flat-market cash/fee comparison:", result, flush=True)
        frame.get_by_text("Brokerage statement", exact=True).click()
        expect(frame.get_by_role("heading", name="Price freshness")).to_be_visible(timeout=15_000)
        expect(frame.get_by_text("Decision analysis CSV", exact=True)).to_be_visible()
        frame.get_by_text("Transaction log", exact=True).click()
        expect(frame.get_by_text(re.compile("^Scenario minus original:"))).to_have_text(result, timeout=20_000)
        expect(frame.get_by_role("heading", name="Exports")).to_be_visible(timeout=30_000)
        wait_for_render(frame)
        expect(frame.get_by_role("spinbutton", name="Starting cash")).to_have_value("1000.00")
        print("Workspace round trip preserved the balance, edited scenario and result.", flush=True)
        tech = replay(frame, table(EXAMPLES["Tech growth"]), 2, date(2013,1,1), date(2024,12,31), 100, 4.5, name="tech")
        expect(frame.get_by_text(re.compile("placed no orders"))).to_have_count(0)
        player = frame.get_by_role("region", name="Portfolio replay")
        player.get_by_role("button", name="Previous activity").click()
        player.get_by_role("button", name="Preview without this trade").click()
        expect(player.get_by_text(re.compile("^Preview without row 4"))).to_be_visible(timeout=30_000)
        player.get_by_role("button", name="Clear preview").click()
        expect(player.get_by_role("button", name="Clear preview")).to_be_hidden(timeout=15_000)
        expect(frame.get_by_text(re.compile("^Scenario minus original:"))).to_have_text(tech)
        print("Transaction log trade preview and reset passed.", flush=True)
        expect(report).to_contain_text("Largest trade effect")
        expect(report).to_contain_text("SPY")
        expect(attribution).to_contain_text("USD")
        expect(risk).to_contain_text("Effective holdings")
        expect(behavior).to_contain_text("Sale versus entry")
        select_radio(frame, "Trading pace")
        expect(frame.get_by_role("region", name="Most active months")).to_contain_text("orders")
        select_radio(frame, "Sale timing")
        expect(behavior).to_contain_text("Sale versus entry")
        frame.get_by_text("Hold instead", exact=True).click()
        expect(frame.get_by_text(re.compile("^Keep the position by skipping"))).to_be_visible()
        run_experiment(frame)
        experiment = frame.get_by_role("region", name="Experiment result")
        expect(experiment).to_contain_text("Row 2 · Hold instead", timeout=30_000)
        expect(frame.get_by_text(re.compile("^Scenario minus original:"))).to_have_text(tech)
        print("Modeled trade experiment preserved the saved scenario.", flush=True)
        frame.get_by_role("button", name="Rank trades", exact=True).click()
        expect(frame.get_by_text("Decision analysis CSV", exact=True)).to_be_visible(timeout=30_000)
        # The ranking appears before Streamlit finishes replacing the previous results.
        wait_for_render(frame)
        inspector = frame.get_by_text("Inspect a trade", exact=True)
        expect(inspector).to_be_visible()
        trade_detail = frame.get_by_text(re.compile("^Skipping this trade would change"))
        # The final ranking render can remount a collapsed expander while it is
        # opening. Reopen it once if necessary and still require visible details.
        for attempt in range(2):
            if not trade_detail.is_visible():
                inspector.click()
            try:
                expect(trade_detail).to_be_visible()
                break
            except AssertionError:
                if attempt:
                    raise
                wait_for_render(frame)
        print("Tech growth, skip the 2017 switch, through 2024-12-31:", tech, flush=True)
        mixed = table([("2024-03-04", "Initial", "", "AAPL,THYAO.IS", "40,40"),
                       ("2024-03-06", "Fee", "", "", "")])
        mixed.loc[1, "Amount"] = "10"
        lira = replay(frame, mixed, 2, date(2024,3,4), date(2024,3,6), 1000, 0, name="istanbul", report="TRY")
        expect(frame.get_by_text(re.compile("^Amounts in TRY"))).to_be_visible()
        expect(report).to_contain_text("TRY")
        expect(attribution).to_contain_text("TRY")
        select_radio(frame, "By source")
        expect(attribution).to_contain_text("Currency moves")
        select_radio(frame, "Stress tests")
        expect(risk).to_contain_text("Effect (TRY)")
        expect(risk).to_contain_text("THYAO.IS")
        expect(risk).to_contain_text("AAPL")
        select_radio(frame, "Trading pace")
        expect(behavior).to_contain_text("1 order across 1 trading day")
        expect(behavior).to_contain_text("0.00 TRY")
        print("Cash, long-history and mixed-market behavior in TRY passed.", flush=True)
        print("Risk checks for cash, stock concentration and mixed-market stress in TRY passed.", flush=True)
        print("Cash, US stocks and mixed-market attribution in TRY passed.", flush=True)
        expect(experiment).to_have_count(0)
        print("Cash-only, benchmark and reporting-currency insights passed.", flush=True)
        expect(frame.get_by_text("Decision analysis CSV", exact=True)).to_have_count(0)
        assert lira.startswith("Scenario minus original: +"), lira
        # Only the local fixture server has immutable prices. Yahoo can revise history.
        if urlparse(APP_URL).hostname in ("localhost", "127.0.0.1"):
            assert "+2.18 per 100" in tech, tech
            assert "+1.00 per 100" in lira and "+0.96 pp" in lira, lira
        print("Mixed AAPL and THYAO.IS with the benchmark in TRY:", lira, flush=True)
        europe = table([("2024-03-04", "Initial", "", "SAP.DE,NESN.SW", "40,40"),
                        ("2024-03-06", "Fee", "", "", "")])
        europe.loc[1, "Amount"] = "10"
        outcome = replay(frame, europe, 2, date(2024, 3, 4), date(2024, 3, 6), 1000, 0,
                         name="europe", report="CHF", compare_currencies=True)
        assert outcome.startswith("Scenario minus original: +"), outcome
        expect(frame.get_by_text(re.compile("^Amounts in CHF"))).to_be_visible()
        currencies = frame.get_by_role("region", name="Currency comparison")
        expect_report(currencies, "CHF · Report")
        expect(currencies).not_to_contain_text("Check ")
        expect(attribution).to_contain_text("CHF")
        print("Mixed SAP.DE and NESN.SW passed in CHF with four complete currency comparisons.", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
