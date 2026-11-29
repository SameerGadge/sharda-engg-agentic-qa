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

  // Enquiry form -> WhatsApp message
  var form = document.getElementById("enquiry-form");
  var err = document.getElementById("form-error");
  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var d = new FormData(form);
    var name = (d.get("name") || "").trim();
    var phone = (d.get("phone") || "").trim();
    if (!name || !phone) { err.hidden = false; return; }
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
