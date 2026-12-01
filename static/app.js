/* ==========================================================================
   Pregúntale a la UPQ - lógica de la página
   Habla con el servidor local (app_web.py) por /api/info y /api/chat.
   El historial y los ajustes se guardan solo en este navegador (localStorage).
   ========================================================================== */
(() => {
  "use strict";

  // ---------------------------------------------------------------- Utilidades
  const $ = (sel) => document.querySelector(sel);
  const el = (tag, attrs = {}, ...hijos) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v;
      else if (k === "html") n.innerHTML = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
    }
    for (const h of hijos.flat()) if (h != null) n.append(h);
    return n;
  };
  const esperar = (ms) => new Promise((r) => setTimeout(r, ms));
  const reducirMovimiento = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const almacen = {
    leer(clave, defecto) {
      try { const v = localStorage.getItem(clave); return v == null ? defecto : JSON.parse(v); }
      catch { return defecto; }
    },
    guardar(clave, valor) {
      try { localStorage.setItem(clave, JSON.stringify(valor)); } catch { /* sin almacenamiento */ }
    },
  };

  const ICONO_EXTERNO = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/></svg>';

  // Preguntas frecuentes agrupadas por trámite
  const SUGERENCIAS = [
    { grupo: "Si repruebas", preguntas: ["Reprobé una materia, ¿qué hago?", "¿Qué es el ETC?", "¿Cuánto cuesta recursar?"] },
    { grupo: "Pagos y costos", preguntas: ["¿Cuánto cuesta la reinscripción?", "Ya pagué y no aparece mi pago", "¿Cuánto cuesta el kárdex?"] },
    { grupo: "Trámites", preguntas: ["Perdí mi credencial, ¿qué hago?", "¿Cómo me doy de baja temporal?", "Quiero cambiarme de carrera"] },
    { grupo: "Campus y calendario", preguntas: ["¿A qué hora pasa la ruta de Pedro Escobedo?", "¿Cuándo son las vacaciones de invierno?", "¿Qué carreras ofrece la UPQ?"] },
  ];

  // ---------------------------------------------------------------- Estado
  const estado = {
    info: null,
    conversaciones: almacen.leer("upq.conversaciones", []),
    actual: null,
    ajustes: Object.assign({ tema: "sistema", umbral: null, detalles: false }, almacen.leer("upq.ajustes", {})),
    enviando: false,
  };

  const dom = {
    mensajes: $("#mensajes"), sugerencias: $("#sugerencias"), form: $("#formulario"), entrada: $("#entrada"),
    enviar: $("#btnEnviar"), nueva: $("#btnNueva"), etiqueta: $("#etiquetaPregunta"),
    lista: $("#listaHistorial"), vacio: $("#historialVacio"), cabecera: $("#cabecera"),
    modal: $("#modalAjustes"), rango: $("#rangoUmbral"), valorUmbral: $("#valorUmbral"),
    chkDetalles: $("#chkDetalles"), toast: $("#toast"),
  };

  // ---------------------------------------------------------------- Texto enriquecido
  const escapar = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /** Convierte texto plano (con **negritas**, URLs, correos y teléfono) a HTML seguro. */
  function formatear(texto) {
    let h = escapar(texto);
    h = h.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\bhttps?:\/\/[^\s<]+[^\s<.,;:)]/g, (u) => `<a href="${u}" target="_blank" rel="noopener">${u.replace(/^https?:\/\/(www\.)?/, "")}</a>`);
    h = h.replace(/(?<![\w./])upq\.mx(?![\w/])/g, '<a href="https://www.upq.mx" target="_blank" rel="noopener">upq.mx</a>');
    h = h.replace(/\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b/g, (m) => `<a href="mailto:${m}">${m}</a>`);
    h = h.replace(/\b(442 ?101 ?9000)\b/g, '<a href="tel:+524421019000">$1</a>');
    return h.split(/\n{2,}/).map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
  }

  /**
   * Revela la respuesta palabra por palabra (ola de opacidad + desenfoque).
   * Propósito: que el texto nuevo no aparezca de golpe. Toda la ola dura menos de ~1 s
   * aunque la respuesta sea larga; con "reducir movimiento" solo se desvanece.
   * Devuelve una promesa que se resuelve cuando termina.
   */
  function revelar(contenedor) {
    if (reducirMovimiento) {
      contenedor.classList.add("revela-suave");
      return esperar(150);
    }
    const nodos = [];
    const walker = document.createTreeWalker(contenedor, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) if (walker.currentNode.textContent.trim()) nodos.push(walker.currentNode);
    const total = nodos.reduce((a, n) => a + n.textContent.split(/\s+/).filter(Boolean).length, 0);
    const paso = Math.max(5, Math.min(18, 650 / Math.max(total, 1)));   // ms entre palabras
    let i = 0;
    for (const nodo of nodos) {
      const frag = document.createDocumentFragment();
      for (const parte of nodo.textContent.split(/(\s+)/)) {
        if (!parte) continue;
        if (/^\s+$/.test(parte)) { frag.append(parte); continue; }
        const w = el("span", { class: "palabra" }, parte);
        w.style.animationDelay = `${Math.round(i++ * paso)}ms`;
        frag.append(w);
      }
      nodo.replaceWith(frag);
    }
    return esperar(Math.round(i * paso) + 280);
  }

  // ---------------------------------------------------------------- Tema
  function temaEfectivo() {
    if (estado.ajustes.tema === "claro") return "light";
    if (estado.ajustes.tema === "oscuro") return "dark";
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function aplicarTema() {
    const t = estado.ajustes.tema;
    if (t === "sistema") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = t === "claro" ? "light" : "dark";
    const oscuro = temaEfectivo() === "dark";
    document.documentElement.classList.toggle("es-oscuro", oscuro);
    $("#btnTema").setAttribute("aria-label", oscuro ? "Cambiar a modo claro" : "Cambiar a modo oscuro");
    for (const r of document.querySelectorAll('input[name="tema"]')) r.checked = r.value === t;
    try { localStorage.setItem("upq.tema", t); } catch { /* sin almacenamiento */ }
  }
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", aplicarTema);

  // ---------------------------------------------------------------- Conversaciones
  const guardarConversaciones = () => almacen.guardar("upq.conversaciones", estado.conversaciones.slice(0, 40));
  const conversacionActual = () => estado.conversaciones.find((c) => c.id === estado.actual) || null;

  function tiempoRelativo(ms) {
    const rtf = new Intl.RelativeTimeFormat("es", { numeric: "auto" });
    const seg = Math.round((ms - Date.now()) / 1000);
    if (Math.abs(seg) < 60) return "hace un momento";
    const min = Math.round(seg / 60);
    if (Math.abs(min) < 60) return rtf.format(min, "minute");
    const hrs = Math.round(min / 60);
    if (Math.abs(hrs) < 24) return rtf.format(hrs, "hour");
    return rtf.format(Math.round(hrs / 24), "day");
  }

  function pintarHistorial() {
    const lista = [...estado.conversaciones].sort((a, b) => b.actualizada - a.actualizada);
    dom.vacio.hidden = lista.length > 0;
    dom.lista.replaceChildren(...lista.map((c) =>
      el("li", { class: "historial__item" + (c.id === estado.actual ? " es-actual" : "") },
        el("button", { class: "historial__abrir", type: "button", onclick: () => abrirConversacion(c.id) }, c.titulo),
        el("span", { class: "historial__fecha" }, tiempoRelativo(c.actualizada)),
        el("button", { class: "enlace historial__borrar", type: "button", "aria-label": `Borrar “${c.titulo}”`,
          onclick: () => borrarConversacion(c.id) }, "Borrar"))));
  }

  function hayConversacion(si) {
    dom.nueva.hidden = !si;
    dom.etiqueta.textContent = si ? "Haz otra pregunta" : "Escribe tu pregunta";
  }

  function nuevaConversacion() {
    estado.actual = null;
    dom.mensajes.replaceChildren();
    hayConversacion(false);
    pintarHistorial();
    window.scrollTo({ top: 0, behavior: reducirMovimiento ? "auto" : "smooth" });
    dom.entrada.focus({ preventScroll: true });
  }

  function abrirConversacion(id) {
    const c = estado.conversaciones.find((x) => x.id === id);
    if (!c) return;
    estado.actual = id;
    dom.mensajes.replaceChildren();
    let folio = 0;
    let bloque = null;
    for (const m of c.mensajes) {
      if (m.rol === "user") { bloque = bloquePregunta(m.texto); dom.mensajes.append(bloque.nodo); }
      else if (bloque) bloque.cuerpo.append(...respuesta(m.datos, { folio: ++folio, hora: m.hora }).partes);
    }
    hayConversacion(true);
    pintarHistorial();
    dom.mensajes.firstElementChild?.scrollIntoView({ behavior: reducirMovimiento ? "auto" : "smooth", block: "start" });
  }

  function borrarConversacion(id) {
    estado.conversaciones = estado.conversaciones.filter((c) => c.id !== id);
    guardarConversaciones();
    if (estado.actual === id) nuevaConversacion(); else pintarHistorial();
    avisar("Conversación borrada");
  }

  // ---------------------------------------------------------------- Pregunta y respuesta
  /** Cada pregunta es un encabezado de la página; su respuesta va debajo como texto corrido. */
  function bloquePregunta(texto) {
    const cuerpo = el("div", { class: "qa__cuerpo" });
    const nodo = el("article", { class: "qa" }, el("h2", { class: "qa__pregunta" }, texto), cuerpo);
    return { nodo, cuerpo };
  }

  const SIN_INFORMACION = new Set(["fallback", "fuera_de_tema"]);
  const fmtHora = (ms) => new Date(ms || Date.now()).toLocaleTimeString("es-MX", { hour: "2-digit", minute: "2-digit" });

  /** Devuelve las partes de una respuesta: texto, fuente, más información y pie. */
  function respuesta(d, { folio = 1, hora } = {}) {
    const cortesia = d.tipo === "intencion" && ["saludo", "despedida", "mas_detalles"].includes(d.intencion);
    let html = "";
    if (d.uso_contexto) html += `<p class="qa__nota">Seguí con el tema anterior.</p>`;
    if ((d.tipo === "busqueda" || d.tipo === "detalles") && d.titulo) html += `<p class="qa__subtitulo">${escapar(d.titulo)}</p>`;
    html += formatear(d.respuesta);
    if (d.restantes) html += `<p class="qa__nota">Escribe «más detalles» para ver más (${d.restantes} disponibles).</p>`;
    const texto = el("div", { class: "qa__texto" + (SIN_INFORMACION.has(d.tipo) ? " qa__texto--sin-info" : ""), html });

    // Fuente oficial, como nota al pie del artículo
    let fuente = null;
    if (SIN_INFORMACION.has(d.tipo)) {
      fuente = el("p", { class: "qa__fuente qa__fuente--sin-info" }, "Sin información oficial publicada sobre esto.");
    } else if (!cortesia && d.fuentes && d.fuentes.length) {
      fuente = el("p", { class: "qa__fuente" }, "Fuente: ",
        ...d.fuentes.flatMap((f, i) => [i ? " · " : null,
          el("a", { href: f.url, target: "_blank", rel: "noopener", html: `${escapar(f.titulo)}${ICONO_EXTERNO}` })]));
    }

    let mas = null;
    if (d.relacionados && d.relacionados.length) {
      mas = el("details", { class: "qa__mas", open: d.relacionados.some((r) => r.destacado) },
        el("summary", {}, `Más información de documentos oficiales (${d.relacionados.length})`),
        el("div", { class: "qa__mas-lista" }, d.relacionados.map((r) =>
          el("div", { class: "qa__mas-item" },
            el("p", { class: "qa__subtitulo" }, r.titulo),
            el("p", {}, r.texto),
            el("a", { href: r.fuente_url, target: "_blank", rel: "noopener", html: `${escapar(r.fuente_titulo)}${ICONO_EXTERNO}` })))));
    }

    const pie = el("p", { class: "qa__pie" },
      el("span", {}, `Folio ${String(folio).padStart(3, "0")}`),
      el("time", {}, fmtHora(hora)),
      el("button", { class: "enlace", type: "button", onclick: async () => {
        try { await navigator.clipboard.writeText(texto.innerText); avisar("Respuesta copiada"); }
        catch { avisar("No se pudo copiar"); }
      } }, "Copiar respuesta"),
      estado.ajustes.detalles ? el("span", { class: "qa__tecnico" }, detalleTecnico(d)) : null);

    return { texto, fuente, mas, pie, partes: [texto, fuente, mas, pie].filter(Boolean) };
  }

  function detalleTecnico(d) {
    let s = `${d.intencion} · ${(d.confianza * 100).toFixed(0)}%`;
    if (d.similitud != null) s += ` · similitud ${d.similitud.toFixed(2)}`;
    if (d.rechazo != null) s += ` · fuera de tema ${(d.rechazo * 100).toFixed(0)}%`;
    return s;
  }

  function indicadorBuscando() {
    return el("p", { class: "buscando", role: "status" },
      el("span", { class: "buscando__barra", "aria-hidden": "true" }), "Buscando en documentos oficiales…");
  }

  // ---------------------------------------------------------------- Envío
  async function enviar(texto) {
    texto = texto.trim();
    if (!texto || estado.enviando) return;
    estado.enviando = true;
    actualizarBoton();

    let c = conversacionActual();
    if (!c) {
      c = { id: Date.now().toString(36), titulo: texto.length > 60 ? texto.slice(0, 59) + "…" : texto,
            creada: Date.now(), actualizada: Date.now(), mensajes: [] };
      estado.conversaciones.unshift(c);
      estado.actual = c.id;
    }
    const bloque = bloquePregunta(texto);
    bloque.nodo.classList.add("qa--entra");
    dom.mensajes.append(bloque.nodo);
    c.mensajes.push({ rol: "user", texto });
    c.actualizada = Date.now();
    guardarConversaciones();
    hayConversacion(true);
    pintarHistorial();

    dom.entrada.value = "";
    autoAjustar();
    const buscando = indicadorBuscando();
    bloque.cuerpo.append(buscando);
    bloque.nodo.scrollIntoView({ behavior: reducirMovimiento ? "auto" : "smooth", block: "start" });

    try {
      const [res] = await Promise.all([
        fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mensaje: texto, umbral: estado.ajustes.umbral, contexto: c.contexto || null }),
        }),
        esperar(reducirMovimiento ? 0 : 450),
      ]);
      const datos = await res.json();
      if (!res.ok) throw new Error(datos.error || "Error del servidor");

      buscando.remove();
      c.contexto = datos.contexto;              // memoria para el siguiente turno
      const hora = Date.now();
      c.mensajes.push({ rol: "bot", datos, hora });
      const folio = c.mensajes.filter((x) => x.rol === "bot").length;
      c.actualizada = Date.now();
      guardarConversaciones();

      // Secuencia: primero el texto (ola de palabras), después la fuente y lo demás
      const r = respuesta(datos, { folio, hora });
      const despues = [r.fuente, r.mas, r.pie].filter(Boolean);
      despues.forEach((n) => { n.classList.add("aparece"); n.hidden = true; });
      bloque.cuerpo.append(...r.partes);
      await revelar(r.texto);
      despues.forEach((n) => { n.hidden = false; });
    } catch (err) {
      buscando.remove();
      const reintentar = el("button", { class: "boton boton--secundario", type: "button",
        onclick: () => { bloque.nodo.remove(); c.mensajes.pop(); guardarConversaciones(); enviar(texto); } }, "Reintentar");
      bloque.cuerpo.append(el("p", { class: "qa__error" },
        "No pude conectar con el servidor del asistente. ¿Sigue corriendo app_web.py? "), reintentar);
      console.error(err);
    } finally {
      estado.enviando = false;
      actualizarBoton();
      pintarHistorial();
      if (matchMedia("(pointer: fine)").matches) dom.entrada.focus({ preventScroll: true });
    }
  }

  // ---------------------------------------------------------------- Campo de pregunta
  function autoAjustar() {
    dom.entrada.style.height = "";
    if (dom.entrada.value) dom.entrada.style.height = Math.min(dom.entrada.scrollHeight, 200) + "px";
    dom.entrada.style.overflowY = dom.entrada.scrollHeight > 200 ? "auto" : "hidden";
    actualizarBoton();
  }
  function actualizarBoton() { dom.enviar.disabled = estado.enviando || !dom.entrada.value.trim(); }
  dom.entrada.addEventListener("input", autoAjustar);
  dom.entrada.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); enviar(dom.entrada.value); }
  });
  dom.form.addEventListener("submit", (e) => { e.preventDefault(); enviar(dom.entrada.value); });
  dom.nueva.addEventListener("click", nuevaConversacion);

  // Encabezado: una línea fina aparece cuando la página ya se desplazó (indica que hay contenido arriba)
  const alDesplazar = () => dom.cabecera.classList.toggle("con-scroll", window.scrollY > 8);
  window.addEventListener("scroll", alDesplazar, { passive: true });
  alDesplazar();

  // ---------------------------------------------------------------- Ajustes
  function guardarAjustes() { almacen.guardar("upq.ajustes", estado.ajustes); }
  function umbralEfectivo() { return estado.ajustes.umbral ?? estado.info?.umbral ?? 0.3; }
  function pintarUmbral() {
    const u = umbralEfectivo();
    dom.rango.value = u;
    dom.valorUmbral.textContent = u.toFixed(2);
  }

  $("#btnAjustes").addEventListener("click", () => { pintarUmbral(); dom.chkDetalles.checked = estado.ajustes.detalles; dom.modal.showModal(); });
  dom.modal.addEventListener("click", (e) => { if (e.target === dom.modal) dom.modal.close(); });
  for (const r of document.querySelectorAll('input[name="tema"]')) {
    r.addEventListener("change", () => { estado.ajustes.tema = r.value; guardarAjustes(); aplicarTema(); });
  }
  dom.rango.addEventListener("input", () => {
    estado.ajustes.umbral = parseFloat(dom.rango.value);
    dom.valorUmbral.textContent = estado.ajustes.umbral.toFixed(2);
    guardarAjustes();
  });
  $("#btnUmbralRec").addEventListener("click", () => { estado.ajustes.umbral = null; guardarAjustes(); pintarUmbral(); });
  dom.chkDetalles.addEventListener("change", () => {
    estado.ajustes.detalles = dom.chkDetalles.checked;
    guardarAjustes();
    if (estado.actual) abrirConversacion(estado.actual);
  });
  $("#btnBorrarHistorial").addEventListener("click", () => {
    if (!estado.conversaciones.length) return avisar("No hay historial");
    if (!confirm("¿Borrar todas las conversaciones de este navegador?")) return;
    estado.conversaciones = [];
    guardarConversaciones();
    dom.modal.close();
    nuevaConversacion();
    avisar("Historial borrado");
  });
  $("#btnTema").addEventListener("click", () => {
    estado.ajustes.tema = temaEfectivo() === "dark" ? "claro" : "oscuro";
    guardarAjustes();
    aplicarTema();
  });

  // ---------------------------------------------------------------- Aviso
  let temporizador;
  function avisar(texto) {
    dom.toast.textContent = texto;
    dom.toast.hidden = false;
    clearTimeout(temporizador);
    temporizador = setTimeout(() => { dom.toast.hidden = true; }, 1800);
  }

  // ---------------------------------------------------------------- Inicio
  function pintarSugerencias() {
    dom.sugerencias.replaceChildren(...SUGERENCIAS.map((g) =>
      el("div", { class: "temas__grupo" },
        el("h3", { class: "temas__titulo" }, g.grupo),
        el("ul", { class: "temas__lista" }, g.preguntas.map((p) =>
          el("li", {}, el("button", { class: "temas__pregunta", type: "button", onclick: () => enviar(p) }, p)))))));
  }

  async function cargarInfo() {
    try {
      const res = await fetch("/api/info");
      estado.info = await res.json();
      $("#txtAlgoritmo").textContent = estado.info.algoritmo;
      $("#txtUmbralRec").textContent = estado.info.umbral.toFixed(2);
      for (const n of document.querySelectorAll("[data-info]")) {
        const v = { intenciones: estado.info.intenciones.length, fragmentos: estado.info.fragmentos,
                    algoritmo: estado.info.algoritmo }[n.dataset.info];
        if (v != null) n.textContent = String(v).replace("Regresión", "regresión");
      }
      const dato = (k, v) => [el("dt", {}, k), el("dd", {}, v)];
      $("#infoModelo").replaceChildren(
        ...dato("Algoritmo", estado.info.algoritmo),
        ...dato("Temas", String(estado.info.intenciones.length)),
        ...dato("Fragmentos oficiales", String(estado.info.fragmentos)),
        ...dato("Umbral de búsqueda", estado.info.umbral_busqueda.toFixed(2)));
      pintarUmbral();
    } catch {
      $("#txtAlgoritmo").textContent = "sin conexión";
    }
  }

  aplicarTema();
  pintarSugerencias();
  pintarHistorial();
  autoAjustar();
  cargarInfo();
})();
