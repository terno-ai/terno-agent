"""JavaScript run in the page to read it compactly.

Kept apart from ``engine.py`` because it is long and is plain data. Like the
engine, it imports nothing from ``terno_agent``.

Refs: every element worth acting on gets a ``data-terno-ref="eN"`` attribute.
A ref stays on its element for the life of the document, so refs from an
earlier snapshot still work until the page navigates; new elements get the
next number. Actions find elements by that attribute.
"""

REF_ATTR = "data-terno-ref"
# On fields filled from a sign-in card: their value is never read back.
SECRET_ATTR = "data-terno-secret"

# Defines window.__terno (idempotent) with snapshot / find / text / describe.
PAGE_SCRIPT = r"""
() => {
  if (window.__terno) return;
  const REF = "data-terno-ref";
  const SKIP = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "META", "LINK", "HEAD"]);
  const INTERACTIVE_ROLES = new Set(["clickable", "button", "link", "textbox", "searchbox",
    "checkbox", "radio", "combobox", "listbox", "option", "menuitem", "tab", "switch", "slider",
    "spinbutton", "menuitemcheckbox", "menuitemradio", "treeitem"]);
  const LANDMARKS = new Set(["navigation", "main", "banner", "contentinfo", "complementary",
    "form", "search", "dialog", "region", "list", "table", "row"]);
  const clip = (s, n) => {
    s = (s || "").replace(/\s+/g, " ").trim();
    return s.length > n ? s.slice(0, n) + "..." : s;
  };
  const inputRole = (el) => {
    const t = (el.getAttribute("type") || "text").toLowerCase();
    if (["button", "submit", "reset", "image"].includes(t)) return "button";
    if (t === "checkbox") return "checkbox";
    if (t === "radio") return "radio";
    if (t === "range") return "slider";
    if (t === "number") return "spinbutton";
    if (t === "search") return "searchbox";
    if (t === "hidden") return null;
    return "textbox";
  };
  const roleOf = (el) => {
    const explicit = el.getAttribute("role");
    if (explicit) return explicit.split(" ")[0];
    const tag = el.tagName;
    if (tag === "A") return el.hasAttribute("href") ? "link" : null;
    if (tag === "BUTTON" || tag === "SUMMARY") return "button";
    if (tag === "INPUT") return inputRole(el);
    if (tag === "SELECT") return el.multiple ? "listbox" : "combobox";
    if (tag === "TEXTAREA") return "textbox";
    if (tag === "OPTION") return "option";
    if (/^H[1-6]$/.test(tag)) return "heading";
    if (tag === "IMG") return el.getAttribute("alt") ? "img" : null;
    if (tag === "NAV") return "navigation";
    if (tag === "MAIN") return "main";
    if (tag === "HEADER") return "banner";
    if (tag === "FOOTER") return "contentinfo";
    if (tag === "ASIDE") return "complementary";
    if (tag === "FORM") return "form";
    if (tag === "DIALOG") return "dialog";
    if (tag === "UL" || tag === "OL") return "list";
    if (tag === "LI") return "listitem";
    if (tag === "TABLE") return "table";
    if (tag === "TR") return "row";
    if (el.isContentEditable && !el.parentElement?.isContentEditable) return "textbox";
    if (el.hasAttribute("onclick")) return "clickable";
    return null;
  };
  const labelText = (el) => {
    if (el.id) {
      const label = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (label) return label.innerText;
    }
    const wrap = el.closest("label");
    return wrap ? wrap.innerText : "";
  };
  const nameOf = (el, role) => {
    const aria = el.getAttribute("aria-label");
    if (aria) return clip(aria, 80);
    const by = el.getAttribute("aria-labelledby");
    if (by) {
      const text = by.split(/\s+/).map((id) => document.getElementById(id)?.innerText || "")
        .join(" ");
      if (text.trim()) return clip(text, 80);
    }
    if (el.tagName === "IMG") return clip(el.getAttribute("alt"), 80);
    if (["textbox", "searchbox", "combobox", "listbox", "checkbox", "radio", "slider",
         "spinbutton", "switch"].includes(role)) {
      return clip(labelText(el) || el.getAttribute("placeholder") || el.getAttribute("title")
        || el.getAttribute("name") || "", 80);
    }
    if (el.tagName === "INPUT") return clip(el.value || el.getAttribute("title") || "", 80);
    return clip(el.innerText || el.getAttribute("title") || "", 80);
  };
  const hidden = (el) => {
    if (el.getAttribute("aria-hidden") === "true" || el.hidden) return true;
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") return true;
    if (style.opacity === "0" && el.tagName !== "INPUT") return true;
    return false;
  };
  const isInteractive = (el, role) => INTERACTIVE_ROLES.has(role)
    || el.hasAttribute("onclick")
    || (el.hasAttribute("tabindex") && el.tabIndex >= 0 && role !== null);
  const refOf = (el) => {
    let ref = el.getAttribute(REF);
    if (!ref) {
      window.__ternoNext = (window.__ternoNext || 0) + 1;
      ref = "e" + window.__ternoNext;
      el.setAttribute(REF, ref);
    }
    return ref;
  };
  const stateOf = (el, role) => {
    const bits = [];
    if (el.disabled || el.getAttribute("aria-disabled") === "true") bits.push("disabled");
    if (role === "checkbox" || role === "radio" || role === "switch") {
      const on = el.checked ?? el.getAttribute("aria-checked") === "true";
      bits.push(on ? "checked" : "unchecked");
    }
    if (role === "heading") bits.push("level=" + (el.tagName.match(/\d/)?.[0]
      || el.getAttribute("aria-level") || "2"));
    if (["textbox", "searchbox", "combobox", "spinbutton"].includes(role)) {
      if (el.type === "password" || el.hasAttribute("data-terno-secret")) {
        if (el.value) bits.push('value="***"');
      }
      else if (el.tagName === "SELECT") {
        bits.push(`value="${clip(el.selectedOptions[0]?.text || "", 40)}"`);
        const opts = [...el.options].slice(0, 10).map((o) => clip(o.text, 30));
        if (el.options.length > 10) opts.push(`+${el.options.length - 10} more`);
        bits.push(`options=[${opts.join(" | ")}]`);
      } else if (el.value) bits.push(`value="${clip(el.value, 40)}"`);
    }
    if (el.getAttribute("aria-expanded")) bits.push("expanded=" + el.getAttribute("aria-expanded"));
    return bits.length ? " " + bits.join(" ") : "";
  };
  const line = (el, role, depth) => {
    const name = nameOf(el, role);
    const ref = isInteractive(el, role) ? `[ref=${refOf(el)}] ` : "";
    const href = role === "link" && el.getAttribute("href")
      ? ` -> ${clip(el.getAttribute("href"), 60)}` : "";
    return "  ".repeat(depth) + ref + role + (name ? ` "${name}"` : "") + stateOf(el, role) + href;
  };
  const ownText = (el) => {
    let text = "";
    for (const child of el.childNodes) if (child.nodeType === 3) text += child.textContent;
    return text.replace(/\s+/g, " ").trim();
  };
  const snapshot = (selector, maxDepth, maxChars) => {
    const root = selector ? document.querySelector(selector) : document.body;
    if (!root) return { text: "", error: `No element matches ${selector}` };
    const out = [];
    let size = 0, truncated = false;
    const push = (s) => {
      if (truncated) return;
      if (size + s.length + 1 > maxChars) { truncated = true; return; }
      out.push(s); size += s.length + 1;
    };
    const walk = (el, depth) => {
      if (truncated || SKIP.has(el.tagName) || hidden(el)) return;
      const role = roleOf(el);
      let childDepth = depth;
      if (role && (isInteractive(el, role) || role === "heading" || role === "img")) {
        push(line(el, role, depth));
        // An interactive element's name already holds its text.
        if (isInteractive(el, role) && !(role === "listbox" && el.tagName !== "SELECT")
            && !(role === "combobox" && el.tagName !== "SELECT")) return;
        if (role === "heading") return;
        childDepth = depth + 1;
      } else if (role && LANDMARKS.has(role)) {
        if (maxDepth !== null && depth >= maxDepth) return;
        const name = el.getAttribute("aria-label");
        push("  ".repeat(depth) + role + (name ? ` "${clip(name, 60)}"` : "") + ":");
        childDepth = depth + 1;
      } else if (el.tagName !== "LABEL") {
        // Label text already shows as its control's name.
        const text = ownText(el);
        if (text.length > 1) push("  ".repeat(depth) + "text: " + clip(text, 160));
      }
      for (const child of el.children) walk(child, childDepth);
      if (el.shadowRoot) for (const child of el.shadowRoot.children) walk(child, childDepth);
    };
    walk(root, 0);
    return { text: out.join("\n"), truncated };
  };
  const find = (query, limit) => {
    const q = query.toLowerCase();
    const hits = [];
    for (const el of document.body.querySelectorAll("*")) {
      if (hits.length >= limit) break;
      if (SKIP.has(el.tagName) || hidden(el)) continue;
      const role = roleOf(el);
      if (!role || !(isInteractive(el, role) || role === "heading")) continue;
      const hay = [nameOf(el, role), role, el.getAttribute("placeholder") || "",
        el.getAttribute("title") || ""].join(" ").toLowerCase();
      if (!hay.includes(q)) continue;
      if (!isInteractive(el, role)) refOf(el);
      const text = line(el, role, 0);
      hits.push(text.startsWith("[ref=") ? text : `[ref=${refOf(el)}] ` + text);
    }
    return hits;
  };
  const mainText = (maxChars) => {
    const root = document.querySelector("main, article, [role=main]") || document.body;
    const text = (root.innerText || "").replace(/[ \t]+/g, " ").replace(/\n\s*\n+/g, "\n\n")
      .trim();
    return { text: text.slice(0, maxChars), total: text.length };
  };
  const describe = (ref, x, y, focused) => {
    let el = null;
    if (ref) el = document.querySelector(`[${REF}="${ref}"]`);
    else if (focused) el = document.activeElement;
    else if (x !== null && y !== null) {
      el = document.elementFromPoint(x, y);
      // The element a click there acts on: the nearest actionable ancestor.
      let up = el;
      while (up && !(roleOf(up) && isInteractive(up, roleOf(up)))) up = up.parentElement;
      el = up || el;
    }
    if (!el || el === document.body) return null;
    const role = roleOf(el) || el.tagName.toLowerCase();
    const form = el.form || el.closest("form");
    const submits = form ? [...form.querySelectorAll(
      "button:not([type]), button[type=submit], input[type=submit]")]
      .map((b) => clip(b.innerText || b.value || "", 60)) : [];
    return { role, name: nameOf(el, role), tag: el.tagName.toLowerCase(),
             type: (el.getAttribute("type") || "").toLowerCase(), form_submits: submits };
  };
  window.__terno = { snapshot, find, mainText, describe };
}
"""

# Which document a field belongs to and what it is, read in one step.
FIELD_SCRIPT = """(el) => ({
  origin: el.isConnected ? el.ownerDocument.defaultView?.location.origin : null,
  tag: el.tagName, type: (el.type || "").toLowerCase(),
})"""

# How a sign-in field's form is sent. ``submit`` is the button to click, or null.
LOGIN_FORM_SCRIPT = """(el, submit) => ({
  method: (submit?.getAttribute("formmethod") || el.form?.getAttribute("method") || "")
    .toLowerCase(),
  otherForm: !!submit && !!el.form && (submit.form || submit.closest("form")) !== el.form,
})"""

# Marks a field and draws its text as dots, so neither a snapshot nor a
# screenshot shows it, even after a "show password" button.
MARK_SECRET_SCRIPT = f"""(el) => {{
  el.setAttribute("{SECRET_ATTR}", "");
  el.style.setProperty("-webkit-text-security", "disc", "important");
}}"""

# During a takeover: is the focused field one for a password or code, and what
# does it hold? Looks into same-site frames; "null" = it is in another site's.
FOCUSED_FIELD_SCRIPT = f"""(() => {{
  let doc = document, el = null;
  for (;;) {{
    el = doc.activeElement;
    while (el?.shadowRoot?.activeElement) el = el.shadowRoot.activeElement;
    if (!el || !/^I?FRAME$/.test(el.tagName)) break;
    doc = el.contentDocument;
    if (!doc) return null;
  }}
  if (el?.tagName !== "INPUT") return {{secret: false, password: false}};
  const hints = [el.name, el.id, el.autocomplete, el.placeholder,
    el.getAttribute("aria-label")].join(" ");
  const password = el.type === "password" || el.hasAttribute("{SECRET_ATTR}");
  if (password) el.setAttribute("{SECRET_ATTR}", "");
  const secret = password || /passw|otp|one.?time|code|\\bpin\\b|token|secret|2fa|mfa/i.test(hints);
  return {{secret, password, value: secret ? el.value : ""}};
}})()"""

# After it: password fields the user typed into stay dots, even if shown.
FINISH_TAKEOVER_SCRIPT = f"""(() => {{
  const cover = (doc) => {{
    for (const el of doc.querySelectorAll("[{SECRET_ATTR}]"))
      el.style.setProperty("-webkit-text-security", "disc", "important");
    for (const frame of doc.querySelectorAll("iframe"))
      if (frame.contentDocument) cover(frame.contentDocument);
  }};
  cover(document);
}})()"""
