export default function render({parentElement, data, setStateValue}) {
  const $ = id => parentElement.querySelector("#" + id);
  const {original, other, days, currency, events, omit, error, source} = data;
  const comparing = !!other;
  const preview = !!omit && !error;
  const label = preview ? "Preview" : "What-if";
  const last = days.length - 1;
  const dates = days.map(day => new Date(day + "T00:00:00Z"));
  const timeSpan = dates[last] - dates[0];
  const fmt = options => new Intl.DateTimeFormat("en-US", {timeZone: "UTC", ...options});
  const fullDate = fmt({day: "numeric", month: "short", year: "numeric"});
  const shortDate = fmt(timeSpan < 120 * 86400000 ? {day: "numeric", month: "short"} :
                        timeSpan < 1100 * 86400000 ? {month: "short", year: "numeric"} : {year: "numeric"});
  const number = new Intl.NumberFormat("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2});
  const compact = new Intl.NumberFormat("en-US", {notation: "compact", maximumFractionDigits: 2});
  const amount = value => number.format(value);
  const signed = value => (value >= 0 ? "+" : "") + amount(value);
  const activity = new Map();
  for (const event of events) {
    if (!activity.has(event.day)) activity.set(event.day, []);
    activity.get(event.day).push(event);
  }
  const stops = days.flatMap((day, i) => activity.has(day) ? [i] : []);
  const palette = ["#4879ea", "#13ad99", "#a57bee", "#f4a448", "#e56e90", "#32aad6", "#bf8058"];
  const colors = new Map([["Cash", "#94a4ba"], ["Other", "#64728a"]]);
  for (const series of [original, other]) {
    if (!series) continue;
    for (const book of series.books) {
      for (const [name] of book) {
        if (!colors.has(name)) colors.set(name, palette[(colors.size - 2) % palette.length]);
      }
    }
  }

  let selected = last, showOther = preview, timer, frame, scrollFrame;
  let x, focus, clip, guide;
  const slider = $("slider");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  $("progress").hidden = true;
  $("replay").removeAttribute("aria-busy");
  $("reset").disabled = false;
  slider.max = last;
  slider.disabled = $("play").disabled = !last;
  $("switch").hidden = $("compare").hidden = $("difference").hidden = !comparing;
  $("other").textContent = $("alternate").textContent = label;
  $("money").textContent = currency;
  $("unit").textContent = data.measure === "Balance" ? currency : data.measure;
  $("hint").textContent = !last ? "One closing valuation." :
    data.markers && stops.length ? "Select a dot for activity or drag the slider to explore each close." :
    "Select a date on the chart or drag the slider to explore each close.";
  $("notice").hidden = !omit;
  if (omit) {
    const name = source.toLowerCase() + " " + omit;
    $("scenario").textContent = error ? "Cannot skip " + name : "Preview without " + name + " · " +
      events.find(event => event.row === omit).title;
    $("impact").textContent = error ? error + " Your comparison is unchanged." :
      "Ending balance change " + signed(other.ending - original.ending) + " " + currency +
      " · Fees saved " + amount(original.fees - other.fees) + " " + currency +
      " · Worst drawdown change " + signed(other.drawdown - original.drawdown) +
      " pp. Compared with the original. Saved settings and exports stay the same.";
  }

  function allocation() {
    $("original").setAttribute("aria-pressed", String(!showOther));
    $("other").setAttribute("aria-pressed", String(showOther));
    const book = (showOther ? other : original).books[selected];
    const total = book.reduce((sum, entry) => sum + entry[1], 0);
    $("total").textContent = total >= 1e6 ? compact.format(total) : amount(total);
    const legend = $("legend");
    legend.replaceChildren();
    if (!total) legend.textContent = "No holdings at this close.";
    const bands = [];
    let start = 0;
    for (const [name, value] of book) {
      const pct = value / total * 100;
      const color = colors.get(name);
      bands.push(color + " " + start + "% " + (start + pct) + "%");
      start += pct;
      const slice = document.createElement("div");
      slice.className = "slice";
      slice.setAttribute("role", "listitem");
      const dot = document.createElement("i");
      dot.style.background = color;
      slice.append(dot);
      for (const text of [name, amount(value), pct.toFixed(1) + "%"]) {
        const part = document.createElement(slice.children.length === 1 ? "strong" : "span");
        part.textContent = text;
        slice.append(part);
      }
      legend.append(slice);
    }
    $("ring").style.background = !bands.length ? "var(--edge)" :
      bands.length === 1 ? colors.get(book[0][0]) : "conic-gradient(" + bands.join(",") + ")";
  }

  function instructions() {
    const rows = $("events");
    rows.replaceChildren();
    const todays = activity.get(days[selected]) || [];
    $("when").textContent = fullDate.format(dates[selected]);
    function add(title, detail, action, click) {
      const row = document.createElement("div");
      row.className = "event";
      const info = document.createElement("div");
      const main = document.createElement("strong");
      main.textContent = title;
      const sub = document.createElement("small");
      sub.textContent = detail;
      if (title) info.append(main);
      info.append(sub);
      row.append(info);
      if (action) {
        const button = document.createElement("button");
        button.textContent = action;
        button.onclick = click;
        row.append(button);
      }
      rows.append(row);
    }
    for (const event of todays) {
      const active = event.row === omit && preview;
      const detail = [source + " " + event.row, event.detail, active ? "Skipped in preview" : ""].filter(Boolean);
      add(event.title, detail.join(" · "), event.trade && event.row !== omit ? "Preview without this trade" : "",
          () => request(event.row));
    }
    if (!todays.length) {
      const near = stops.findLast(i => i < selected) ?? stops[0];
      const hasActivity = near !== undefined;
      add("", hasActivity ? "No activity at this close." : "No activity in this period.",
          hasActivity ? "View " + fullDate.format(dates[near]) + " activity" : "", () => jump(near));
    }
  }

  // Build the paths only when the container changes size. Playback moves a clip and two points.
  const svg = $("plot");
  function node(name, attributes, parent = svg) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
    parent.append(el);
    return el;
  }
  function draw() {
    const {width, height} = svg.getBoundingClientRect();
    if (!width || !height) return;
    svg.replaceChildren();
    const paths = [original, other].filter(Boolean);
    let high = -Infinity, low = Infinity;
    for (const path of paths) for (const v of path.values) {
      high = Math.max(high, v);
      low = Math.min(low, v);
    }
    const pad = (high - low) * .08 || Math.abs(high) * .01 || 1;
    high += pad;
    low -= pad;
    const digits = Math.min(6, Math.max(0, 1 - Math.floor(Math.log10((high - low) / 4))));
    const tick = value => Math.abs(value) >= 100000 ? compact.format(value) : value.toFixed(digits);
    const left = Math.max(tick(high).length, tick(low).length) * 7 + 11;
    const right = width - 10, top = 12, bottom = height - 25;
    x = dates.map(day => !last ? (left + right) / 2 : left + (day - dates[0]) / timeSpan * (right - left));
    const y = value => top + (high - value) / (high - low) * (bottom - top);
    for (let i = 0; i <= 4; i++) {
      const value = low + (high - low) * i / 4;
      node("line", {x1:left, x2:right, y1:y(value), y2:y(value), stroke:"var(--edge)"});
      node("text", {x:left-9, y:y(value)+4, "text-anchor":"end"}).textContent = tick(value);
    }
    const ticks = Math.min(last, Math.max(1, Math.floor((right - left) / 100)));
    let previous = "", previousX = -Infinity;
    for (let i = 0; i <= ticks; i++) {
      const index = Math.round(i * last / (ticks || 1));
      const label = shortDate.format(dates[index]);
      if (i && i < ticks && (x[index] < previousX + 80 || x[index] > right - 80)) continue;
      if (label === previous) continue;
      node("text", {x:x[index], y:height - 4,
        "text-anchor":!ticks ? "middle" : !i ? "start" : i === ticks ? "end" : "middle"}).textContent = label;
      previous = label;
      previousX = x[index];
    }
    const clipPath = node("clipPath", {id:"past"}, node("defs", {}));
    clip = node("rect", {x:0, y:0, height}, clipPath);
    focus = [];
    for (const path of paths) {
      const color = path === original ? "var(--blue)" : "var(--purple)";
      const d = path.values.map((v, i) => (i ? "L" : "M") + x[i].toFixed(2) + "," + y(v).toFixed(2)).join("");
      const style = {d, fill:"none", stroke:color, "stroke-width":2.7, "stroke-linejoin":"round",
                     "stroke-dasharray":path === original ? "none" : "7 5"};
      node("path", {...style, opacity:.23});
      node("path", {...style, "clip-path":"url(#past)"});
      focus.push({color, path, y});
    }
    if (data.markers) for (const i of stops) {
      const marker = node("g", {class:"marker"});
      const center = {cx:x[i], cy:y(original.values[i])};
      node("circle", {...center, r:5, fill:"var(--surface)", stroke:"var(--blue)", "stroke-width":2.3}, marker);
      node("circle", {...center, r:15, fill:"transparent"}, marker);
      node("title", {}, marker).textContent = fullDate.format(dates[i]) + " · " +
        activity.get(days[i]).map(e => e.title).join(" · ");
      marker.onclick = event => { event.stopPropagation(); jump(i); };
    }
    guide = node("line", {y1:top, y2:bottom, stroke:"var(--quiet)", "stroke-dasharray":"3 4", "pointer-events":"none"});
    for (const point of focus) {
      point.el = node("circle", {r:5.5, fill:point.color, stroke:"var(--surface)", "stroke-width":2, "pointer-events":"none"});
    }
    cursor();
  }

  function cursor() {
    if (!x) return;
    const left = x[selected];
    clip.setAttribute("width", left + .5);
    guide.setAttribute("x1", left);
    guide.setAttribute("x2", left);
    for (const {el, y, path} of focus) {
      el.setAttribute("cx", left);
      el.setAttribute("cy", y(path.values[selected]));
    }
  }
  svg.onclick = event => {
    if (!x) return;
    const target = event.clientX - svg.getBoundingClientRect().left;
    const i = x.findIndex(v => v >= target);
    jump(i < 0 ? last : i && target - x[i-1] < x[i] - target ? i-1 : i);
  };

  function select(i) {
    selected = i;
    slider.value = i;
    const date = fullDate.format(dates[i]);
    $("date").textContent = date;
    $("date").dateTime = days[i];
    $("value").textContent = amount(original.values[i]);
    let summary = date + ", original " + amount(original.values[i]);
    if (other) {
      $("otherValue").textContent = amount(other.values[i]);
      $("delta").textContent = signed(other.values[i] - original.values[i]);
      summary += ", " + label + " " + amount(other.values[i]);
    }
    slider.setAttribute("aria-valuetext", summary + " " + $("unit").textContent);
    const stale = original.carried[i] || other?.carried[i];
    const estimate = preview && (original.carried[last] || other.carried[last]);
    $("stale").hidden = !stale && !estimate;
    $("stale").textContent = (stale ? "This date uses an earlier close for at least one holding. " : "") +
        (estimate ? "The ending change is an estimate based on earlier closes." : "");
    $("previous").disabled = !stops.length || i <= stops[0];
    $("next").disabled = !stops.length || i >= stops.at(-1);
    cursor();
    allocation();
    instructions();
  }
  function pause() {
    clearTimeout(timer);
    timer = undefined;
    $("play").classList.remove("running");
    $("play").lastElementChild.textContent = "Play";
  }
  function jump(i) {
    pause();
    select(i);
    if (!reduced.matches && activity.has(days[i])) {
      $("events").animate([{opacity: .6}, {opacity: 1}], 150);
    }
  }
  function request(row) {
    pause();
    if (!$("progress").hidden) return;
    $("progress").textContent = row ? "Replaying without this trade…" : "Restoring your comparison…";
    $("progress").hidden = false;
    $("replay").setAttribute("aria-busy", "true");
    $("reset").disabled = true;
    $("events").querySelectorAll("button").forEach(button => { button.disabled = true; });
    $("replay").dataset.requested = String(row);
    setStateValue("omit", row);
  }
  $("play").onclick = () => {
    if (timer) return pause();
    if (selected === last) select(0);
    $("play").classList.add("running");
    $("play").lastElementChild.textContent = "Pause";
    // Long histories sample real closes but always stop at the next activity date.
    const step = Math.max(1, Math.ceil(last / 400));
    const interval = Math.min(950, Math.max(45, 11000 / last));
    function advance() {
      select(Math.min(last, selected + step, stops.find(i => i > selected) ?? last));
      if (selected === last) return pause();
      schedule();
    }
    function schedule() {
      timer = setTimeout(advance, activity.has(days[selected]) ? Math.max(interval, 700) : interval);
    }
    schedule();
  };
  slider.oninput = () => jump(Number(slider.value));
  $("previous").onclick = () => jump(stops.findLast(i => i < selected));
  $("next").onclick = () => jump(stops.find(i => i > selected));
  function switchAllocation(useOther) {
    if (showOther === useOther) return;
    showOther = useOther;
    allocation();
    if (!reduced.matches) {
      $("ring").animate([{opacity: .65, transform: "scale(.97)"}, {opacity: 1, transform: "scale(1)"}],
                       {duration: 200, easing: "ease-out"});
      $("legend").animate([{opacity: .55}, {opacity: 1}], 180);
    }
  }
  $("original").onclick = () => switchAllocation(false);
  $("other").onclick = () => switchAllocation(true);
  $("reset").onclick = () => request(0);
  select(last);
  // Keep a result in view after a user request, without scrolling on initial load or unrelated reruns.
  if ($("replay").dataset.requested === String(omit || 0)) {
    delete $("replay").dataset.requested;
    scrollFrame = requestAnimationFrame(() => {
      $("replay").scrollIntoView({block: "start", behavior: "instant"});
      $(omit ? "reset" : "play").focus({preventScroll: true});
    });
  }
  const observer = new ResizeObserver(() => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(draw);
  });
  observer.observe(svg);
  return () => {
    observer.disconnect();
    cancelAnimationFrame(scrollFrame);
    cancelAnimationFrame(frame);
    clearTimeout(timer);
  };
}
