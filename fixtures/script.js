// ==== EDIT THIS: WhatsApp number in international format, digits only (91 + 10-digit mobile) ====
var WHATSAPP_NUMBER = "918975590977";

(function () {
  // Mobile menu
  var toggle = document.querySelector(".nav-toggle");
  var nav = document.getElementById("site-nav");
  toggle.addEventListener("click", function () {
    var open = nav.classList.toggle("open");
    toggle.setAttribute("aria-expanded", open);
  });
  nav.addEventListener("click", function (e) {
    if (e.target.tagName === "A") {
      nav.classList.remove("open");
      toggle.setAttribute("aria-expanded", "false");
    }
  });

  // Footer year
  document.getElementById("year").textContent = new Date().getFullYear();

  // Accepts 98765 43210, 098765-43210, +91 98765 43210, 91(98765)43210 etc.
  // Returns "+91 98765 43210" for a valid Indian mobile number, or "" if invalid.
  function normalisePhone(raw) {
    var digits = String(raw).replace(/[\s\-().]/g, "");
    if (!/^\+?\d+$/.test(digits)) return "";
    digits = digits.replace(/^\+/, "");
    if (digits.length === 12 && digits.indexOf("91") === 0) digits = digits.slice(2);
    else if (digits.length === 11 && digits.charAt(0) === "0") digits = digits.slice(1);
    if (!/^[6-9]\d{9}$/.test(digits)) return "";
    return "+91 " + digits.slice(0, 5) + " " + digits.slice(5);
  }

  // Letters in any language (English, Hindi, Marathi...), with spaces, dots,
  // apostrophes and hyphens between words. At least 2 letters, at most 60 characters.
  // Returns the name with extra spaces removed, or "" if invalid.
  function cleanName(raw) {
    var name = String(raw).replace(/\s+/g, " ").trim();
    if (name.length > 60) return "";
    if (!/^[\p{L}\p{M}]+(?:[ .'\u2019-]+[\p{L}\p{M}]+)*\.?$/u.test(name)) return "";
    if ((name.match(/\p{L}/gu) || []).length < 2) return "";
    return name;
  }

  // Enquiry form -> WhatsApp message
  var form = document.getElementById("enquiry-form");
  var err = document.getElementById("form-error");
  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var d = new FormData(form);
    var nameInput = form.elements.name;
    var phoneInput = form.elements.phone;
    var rawName = (d.get("name") || "").trim();
    var name = cleanName(rawName);
    var phone = normalisePhone(d.get("phone") || "");
    var nameProblem = !rawName ? "Please enter your name."
      : !name ? "Please enter a valid name using letters only, for example Ramesh Patil."
      : "";
    var phoneProblem = !(d.get("phone") || "").trim() ? "Please enter your phone number."
      : !phone ? "Please enter a valid 10-digit Indian mobile number, for example 98765 43210."
      : "";
    nameInput.setAttribute("aria-invalid", nameProblem ? "true" : "false");
    phoneInput.setAttribute("aria-invalid", !nameProblem && phoneProblem ? "true" : "false");
    if (nameProblem || phoneProblem) {
      err.textContent = nameProblem || phoneProblem;
      err.hidden = false;
      (nameProblem ? nameInput : phoneInput).focus();
      return;
    }
    err.hidden = true;
    var msg =
      "Enquiry from website\n" +
      "Name: " + name + "\n" +
      "Phone: " + phone + "\n" +
      "Work type: " + d.get("type") + "\n" +
      "Process: " + d.get("service") + "\n" +
      "Details: " + (d.get("details") || "-");
    window.open("https://wa.me/" + WHATSAPP_NUMBER + "?text=" + encodeURIComponent(msg), "_blank", "noopener");
  });
})();
