/* LIBERO-One docs -- sidebar interactions.
 *
 * The brand block, search field and tool row are rendered by Sphinx templates
 * (see docs/_templates/). This file only wires up behaviour:
 *   - the language dropdown, which rewrites the current URL's language segment
 *     so switching language keeps you on the same page
 *   - the theme toggle, delegating to the pydata theme's own switcher
 *   - a mobile button that opens the primary sidebar
 */

(function () {
  "use strict";

  /* --- Language switcher ------------------------------------------------- */

  // Published layout is /<lang>/<version>/<page>, e.g. /en/latest/running.html.
  // Replacing only the first segment keeps the version and page intact.
  function languageHref(targetLang) {
    var path = window.location.pathname;
    var known = [];
    document.querySelectorAll("[data-lo-lang]").forEach(function (el) {
      known.push(el.getAttribute("data-lo-lang"));
    });

    var parts = path.split("/");
    for (var i = 0; i < parts.length; i++) {
      if (known.indexOf(parts[i]) !== -1) {
        parts[i] = targetLang;
        return parts.join("/") + window.location.search;
      }
    }
    // Not a published layout (e.g. a local build opened from disk): fall back
    // to a sibling directory so local preview still works.
    return "../" + targetLang + "/index.html";
  }

  function initLanguageSwitcher() {
    var wrap = document.querySelector(".lo-lang-wrap");
    if (!wrap) return;

    var toggle = wrap.querySelector("[data-lo-lang-toggle]");
    toggle.addEventListener("click", function (e) {
      e.stopPropagation();
      var open = wrap.classList.toggle("is-open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });

    wrap.querySelectorAll("[data-lo-lang]").forEach(function (link) {
      link.addEventListener("click", function (e) {
        e.preventDefault();
        var lang = link.getAttribute("data-lo-lang");
        if (link.getAttribute("aria-current") === "true") {
          wrap.classList.remove("is-open");
          return;
        }
        window.location.href = languageHref(lang);
      });
    });

    document.addEventListener("click", function () {
      wrap.classList.remove("is-open");
      toggle.setAttribute("aria-expanded", "false");
    });
  }

  /* --- Theme toggle ------------------------------------------------------ */

  // The pydata theme already persists the choice and handles the "auto" mode;
  // our button just cycles light <-> dark through its own API so the two stay
  // in sync.
  function initThemeToggle() {
    var btn = document.querySelector("[data-lo-theme-toggle]");
    if (!btn) return;

    btn.addEventListener("click", function () {
      var current = document.documentElement.dataset.theme || "light";
      var next = current === "dark" ? "light" : "dark";
      if (typeof window.setTheme === "function") {
        window.setTheme(next);
      } else {
        // Older/newer theme builds without the global helper.
        document.documentElement.dataset.theme = next;
        document.documentElement.dataset.mode = next;
        try {
          localStorage.setItem("pst-theme-mode", next);
        } catch (err) {
          /* storage disabled; the toggle still works for this page */
        }
      }
    });
  }

  /* --- Mobile sidebar ---------------------------------------------------- */

  function initMobileToggle() {
    var sidebar = document.querySelector(".bd-sidebar-primary");
    if (!sidebar) return;

    var btn = document.createElement("button");
    btn.className = "lo-sidebar-toggle";
    btn.type = "button";
    btn.setAttribute("aria-label", "Toggle navigation");
    btn.innerHTML = "&#9776;";
    document.body.appendChild(btn);

    btn.addEventListener("click", function () {
      sidebar.classList.toggle("show");
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () {
      initLanguageSwitcher();
      initThemeToggle();
      initMobileToggle();
    });
  } else {
    initLanguageSwitcher();
    initThemeToggle();
    initMobileToggle();
  }
})();
