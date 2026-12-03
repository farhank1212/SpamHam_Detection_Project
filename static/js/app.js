// Small progressive enhancements. The form works without any of this.
(() => {
  "use strict";

  const EXAMPLES = {
    spam: "WINNER!! Claim your free prize of \u00a31000 now, call 09061701461",
    ham: "Are we still on for lunch tomorrow? Let me know when you leave.",
  };

  const form = document.querySelector("form.check");
  if (!form) return;

  const field = form.querySelector("#input_text");
  const counter = form.querySelector("[data-counter]");
  const button = form.querySelector("button[type=submit]");
  const label = button.querySelector(".btn__label");
  const idleText = label.textContent;
  const max = Number(field.getAttribute("maxlength")) || 20000;
  const fmt = new Intl.NumberFormat("en-US");

  function updateCounter() {
    const n = field.value.length;
    counter.textContent = fmt.format(n) + " / " + fmt.format(max);
    counter.classList.toggle("is-near", n >= max * 0.9 && n < max);
    counter.classList.toggle("is-full", n >= max);
  }
  field.addEventListener("input", updateCounter);
  updateCounter();

  // Example chips fill the box so the tool can be tried with one click.
  form.querySelectorAll("[data-example]").forEach((chip) => {
    chip.addEventListener("click", () => {
      field.value = EXAMPLES[chip.dataset.example] || "";
      updateCounter();
      field.focus();
      field.setSelectionRange(field.value.length, field.value.length);
    });
  });

  // Ctrl/Cmd + Enter submits.
  field.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  // While the server works: sweep a light over the slip, show progress, block double submits.
  form.addEventListener("submit", (event) => {
    if (form.dataset.busy === "1") {
      event.preventDefault();
      return;
    }
    if (!field.value.trim()) return; // the server explains this one
    form.dataset.busy = "1";
    form.classList.add("is-loading");
    button.setAttribute("aria-disabled", "true");
    label.textContent = "Checking\u2026";
  });

  // Coming back with the Back button restores the page from cache: reset the busy state.
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    form.dataset.busy = "";
    form.classList.remove("is-loading");
    button.removeAttribute("aria-disabled");
    label.textContent = idleText;
  });
})();
