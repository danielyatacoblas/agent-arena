// Streaming de la corrida con EventSource nativo. Funciona con o sin HTMX.
// Eventos: "step" {column, html} agrega una fila; "done" {runs[{column, html}], error} cierra.
(function () {
  "use strict";

  function start() {
    var root = document.getElementById("arena-run");
    if (!root || root.dataset.done === "1" || !window.EventSource) return;

    var status = document.getElementById("run-status");
    var errorBox = document.getElementById("run-error");
    var url = root.dataset.events + "?after=" + encodeURIComponent(root.dataset.after || "-1");
    var source = new EventSource(url);
    var count = root.querySelectorAll(".step").length;

    function column(index) {
      return root.querySelector('.column[data-column="' + index + '"]');
    }

    source.addEventListener("step", function (ev) {
      var data = JSON.parse(ev.data);
      var col = column(data.column);
      if (!col) return;
      col.querySelector(".steps").insertAdjacentHTML("beforeend", data.html);
      count += 1;
      if (status) status.textContent = "Corriendo… " + count + (count === 1 ? " paso recibido." : " pasos recibidos.");
    });

    source.addEventListener("done", function (ev) {
      source.close();
      root.dataset.done = "1";
      var data = JSON.parse(ev.data);
      (data.runs || []).forEach(function (run) {
        var col = column(run.column);
        if (col) col.querySelector(".column-summary").innerHTML = run.html;
      });
      if (data.error && errorBox) {
        errorBox.textContent = data.error;
        errorBox.hidden = false;
      }
      if (status) status.textContent = "Corrida terminada: " + count + " pasos en total.";
    });

    source.onerror = function () {
      // EventSource reconecta solo y manda Last-Event-ID: el servidor no repite filas.
      if (root.dataset.done === "1") source.close();
      else if (status) status.textContent = "Conexión interrumpida; reintentando…";
    };
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
