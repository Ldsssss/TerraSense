"use strict";

window.LocalizedText = (() => {
  const storage_key = "terrasense-locale";
  const language_toggle = document.getElementById("language-toggle");
  const observed_attributes = ["aria-label", "aria-valuetext", "alt", "placeholder", "title"];
  let catalog = null;
  let current_locale = "zh-CN";
  let mutation_observer = null;
  let translation_map = new Map();
  let translation_entries = [];
  const locale_listeners = new Set();

  function build_translation_map() {
    const source_locale = current_locale === "zh-CN" ? "en-US" : "zh-CN";
    const entries = Object.values(catalog.strings)
      .map(text => [text[source_locale], text[current_locale]])
      .filter(([source, target]) => source && target && source !== target && source.trim());
    translation_map = new Map(entries);
    translation_entries = entries
      .filter(([source]) => source.trim().length > 1)
      .sort((left, right) => right[0].length - left[0].length);
  }

  function translate_text(value) {
    if (!catalog || typeof value !== "string") return value;
    const exact = translation_map.get(value);
    if (exact) return exact;

    let translated = value;
    for (const [source, target] of translation_entries) {
      if (translated.includes(source)) translated = translated.split(source).join(target);
    }
    return translated;
  }

  function localize_text_node(node) {
    if (!node || !node.parentElement || node.parentElement.closest(
      "script, style, textarea, [contenteditable='true'], [translate='no']",
    )) return;
    const translated = translate_text(node.nodeValue);
    if (translated !== node.nodeValue) node.nodeValue = translated;
  }

  function localize_element(element) {
    if (!element || element.nodeType !== Node.ELEMENT_NODE) return;
    const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) localize_text_node(node);
    for (const attribute of observed_attributes) {
      if (!element.hasAttribute(attribute)) continue;
      const value = element.getAttribute(attribute);
      const translated = translate_text(value);
      if (translated !== value) element.setAttribute(attribute, translated);
    }
    for (const child of element.querySelectorAll(observed_attributes.map(name => `[${name}]`).join(","))) {
      for (const attribute of observed_attributes) {
        if (!child.hasAttribute(attribute)) continue;
        const value = child.getAttribute(attribute);
        const translated = translate_text(value);
        if (translated !== value) child.setAttribute(attribute, translated);
      }
    }
  }

  function update_language_toggle() {
    language_toggle.textContent = current_locale === "zh-CN" ? "English" : "中文";
    language_toggle.setAttribute("aria-label", current_locale === "zh-CN" ? "切换界面语言" : "Switch interface language");
    language_toggle.setAttribute("aria-pressed", String(current_locale === "en-US"));
  }

  function set_locale(locale) {
    if (!catalog || !catalog.supported_locales.includes(locale) || locale === current_locale) return;
    current_locale = locale;
    build_translation_map();
    document.documentElement.lang = current_locale;
    try {
      localStorage.setItem(storage_key, current_locale);
    } catch {
      // The selected locale still applies for this page session.
    }
    localize_element(document.documentElement);
    update_language_toggle();
    for (const listener of locale_listeners) listener(current_locale);
  }

  async function load_localized_text() {
    try {
      const response = await fetch("/locales/localized_text.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      catalog = await response.json();
      let saved_locale = null;
      try {
        saved_locale = localStorage.getItem(storage_key);
      } catch {
        saved_locale = null;
      }
      current_locale = catalog.supported_locales.includes(saved_locale)
        ? saved_locale : catalog.default_locale;
      build_translation_map();
      document.documentElement.lang = current_locale;
      localize_element(document.documentElement);
      update_language_toggle();
      language_toggle.disabled = false;
      for (const listener of locale_listeners) listener(current_locale);
      mutation_observer = new MutationObserver(records => {
        for (const record of records) {
          if (record.type === "characterData") localize_text_node(record.target);
          if (record.type === "childList") {
            for (const node of record.addedNodes) {
              if (node.nodeType === Node.ELEMENT_NODE) localize_element(node);
              else if (node.nodeType === Node.TEXT_NODE) localize_text_node(node);
            }
          }
          if (record.type === "attributes") localize_element(record.target);
        }
      });
      mutation_observer.observe(document.body, {
        attributes: true,
        attributeFilter: observed_attributes,
        characterData: true,
        childList: true,
        subtree: true,
      });
    } catch (error) {
      console.error("Unable to load the LocalizedText catalog.", error);
      language_toggle.disabled = true;
    }
  }

  function on_change(listener) {
    locale_listeners.add(listener);
    return () => locale_listeners.delete(listener);
  }

  language_toggle.addEventListener("click", () => {
    set_locale(current_locale === "zh-CN" ? "en-US" : "zh-CN");
  });
  load_localized_text();

  return { on_change, set_locale, translate_text };
})();
