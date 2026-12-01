/* ==========================================================================
   Asistente UPQ - lógica de la interfaz
   Habla con el servidor local (app.py) por /api/info y /api/chat.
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

  const ICONOS = {
    carreras: '<path d="M22 10L12 5 2 10l10 5 10-5z"/><path d="M6 12v5c3 2 9 2 12 0v-5"/>',
    transporte: '<rect x="4" y="3" width="16" height="14" rx="3"/><path d="M4 11h16M8 21l1-4M16 21l-1-4"/><circle cx="8" cy="14" r=".8"/><circle cx="16" cy="14" r=".8"/>',
    costos: '<rect x="2" y="6" width="20" height="13" rx="2"/><circle cx="12" cy="12.5" r="2.5"/><path d="M6 10v.01M18 15v.01"/>',
    titulacion: '<circle cx="12" cy="9" r="6"/><path d="M8.5 14L7 22l5-3 5 3-1.5-8"/>',
    tramites: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6M8 13h8M8 17h5"/>',
    calendario: '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    doc: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/>',
    check: '<path d="M20 6L9 17l-5-5"/>',
    buscar: '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>',
    alerta: '<circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01"/>',
    copiar: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/>',
    arriba: '<path d="M7 10v11M15 5.9L14 10h5.8a2 2 0 0 1 2 2.3l-1.4 7A2 2 0 0 1 18.4 21H7V10l4-8a3 3 0 0 1 3 3.9z"/>',
    abajo: '<path d="M17 14V3M9 18.1l1-4.1H4.2a2 2 0 0 1-2-2.3l1.4-7A2 2 0 0 1 5.6 3H17v11l-4 8a3 3 0 0 1-3-3.9z"/>',
    chev: '<path d="M6 9l6 6 6-6"/>',
    externo: '<path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    basura: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
    reintentar: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    flecha: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  };
  const svg = (nombre) => `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONOS[nombre]}</svg>`;

  // Índice de la ventanilla: preguntas frecuentes agrupadas por trámite (máx. 3 por grupo)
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
    actual: null,          // id de la conversación abierta
    ajustes: Object.assign({ tema: "sistema", umbral: null, detalles: false }, almacen.leer("upq.ajustes", {})),
    opiniones: almacen.leer("upq.opiniones", {}),
    enviando: false,
  };

  const dom = {
    app: $("#app"), chat: $("#chat"), mensajes: $("#mensajes"), bienvenida: $("#bienvenida"),
    sugerencias: $("#sugerencias"), form: $("#formulario"), entrada: $("#entrada"),
    enviar: $("#btnEnviar"), titulo: $("#tituloConversacion"), lista: $("#listaHistorial"),
    vacio: $("#historialVacio"), abajo: $("#btnAbajo"), topbar: document.querySelector(".topbar"),
    modal: $("#modalAjustes"), rango: $("#rangoUmbral"), valorUmbral: $("#valorUmbral"),
    chkDetalles: $("#chkDetalles"), toast: $("#toast"), scrim: $("#scrim"),
  };

  // ---------------------------------------------------------------- Texto enriquecido
  const escapar = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /** Convierte texto plano (con **negritas**, URLs y correos) a HTML seguro. */
  function formatear(texto) {
    let h = escapar(texto);
    h = h.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\bhttps?:\/\/[^\s<]+[^\s<.,;:)]/g, (u) => `<a href="${u}" target="_blank" rel="noopener">${u.replace(/^https?:\/\/(www\.)?/, "")}</a>`);
    h = h.replace(/(?<![\w./])upq\.mx(?![\w/])/g, '<a href="https://www.upq.mx" target="_blank" rel="noopener">upq.mx</a>');
    h = h.replace(/\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b/g, (m) => `<a href="mailto:${m}">${m}</a>`);
    h = h.replace(/\b(442 ?101 ?9000)\b/g, '<a href="tel:+524421019000">$1</a>');
    return h.split(/\n{2,}/).map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
  }

  /** Efecto de escritura palabra por palabra, conservando el formato HTML. */
  async function escribir(contenedor) {
    if (reducirMovimiento) return;
    const nodos = [];
    const walker = document.createTreeWalker(contenedor, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) nodos.push(walker.currentNode);
    const partes = nodos.map((n) => { const t = n.textContent; n.textContent = ""; return t.split(/(\s+)/); });
    const total = partes.reduce((a, p) => a + p.length, 0);
    const porPaso = Math.max(1, Math.ceil(total / 90));   // ~90 pasos como máximo
    contenedor.classList.add("cursor");
    let cuenta = 0;
    for (let i = 0; i < nodos.length; i++) {
      for (const pedazo of partes[i]) {
        nodos[i].textContent += pedazo;
        if (++cuenta % porPaso === 0) { await esperar(16); seguirAbajo(); }
      }
    }
    contenedor.classList.remove("cursor");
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
    dom.app.classList.toggle("is-dark", oscuro);
    $("#txtTema").textContent = oscuro ? "Modo claro" : "Modo oscuro";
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
    if (Math.abs(seg) < 60) return "Hace un momento";
    const min = Math.round(seg / 60);
    if (Math.abs(min) < 60) return rtf.format(min, "minute");
    const hrs = Math.round(min / 60);
    if (Math.abs(hrs) < 24) return rtf.format(hrs, "hour");
    return rtf.format(Math.round(hrs / 24), "day");
  }

  function pintarHistorial() {
    dom.lista.replaceChildren();
    const lista = [...estado.conversaciones].sort((a, b) => b.actualizada - a.actualizada);
    dom.vacio.hidden = lista.length > 0;
    for (const c of lista) {
      dom.lista.append(el("li", { class: "history__item" + (c.id === estado.actual ? " is-active" : "") },
        el("button", { class: "history__open", title: c.titulo, onclick: () => abrirConversacion(c.id) },
          el("span", { class: "history__title" }, c.titulo),
          el("span", { class: "history__time" }, tiempoRelativo(c.actualizada))),
        el("button", { class: "icon-btn history__del", "aria-label": `Borrar “${c.titulo}”`, html: svg("basura"),
          onclick: () => borrarConversacion(c.id) })));
    }
  }

  function nuevaConversacion() {
    estado.actual = null;
    dom.mensajes.replaceChildren();
    dom.bienvenida.hidden = false;
    dom.titulo.textContent = "Nueva conversación";
    pintarHistorial();
    cerrarMenu();
    dom.entrada.focus();
  }

  function abrirConversacion(id) {
    const c = estado.conversaciones.find((x) => x.id === id);
    if (!c) return;
    estado.actual = id;
    dom.bienvenida.hidden = true;
    dom.titulo.textContent = c.titulo;
    dom.mensajes.replaceChildren();
    let folio = 0;
    c.mensajes.forEach((m, i) => {
      if (m.rol === "user") dom.mensajes.append(burbujaUsuario(m.texto));
      else dom.mensajes.append(mensajeAsistente(m.datos, { id: `${c.id}-${i}`, animar: false, folio: ++folio, hora: m.hora }).nodo);
    });
    marcarUltimo();
    pintarHistorial();
    cerrarMenu();
    requestAnimationFrame(() => { dom.chat.scrollTop = dom.chat.scrollHeight; });
  }

  function borrarConversacion(id) {
    estado.conversaciones = estado.conversaciones.filter((c) => c.id !== id);
    guardarConversaciones();
    if (estado.actual === id) nuevaConversacion(); else pintarHistorial();
    avisar("Conversación borrada");
  }

  // ---------------------------------------------------------------- Mensajes
  function burbujaUsuario(texto) {
    return el("div", { class: "msg msg--user" }, el("div", { class: "msg__bubble" }, texto));
  }

  // Sello de cada respuesta: de dónde sale la información (o que no hay información oficial)
  const SELLOS = {
    intencion: { texto: "Respuesta oficial" },
    busqueda: { texto: "Documento oficial" },
    detalles: { texto: "Documento oficial" },
    fallback: { texto: "Sin información oficial", rojo: true },
    fuera_de_tema: { texto: "Sin información oficial", rojo: true },
  };

  function selloDe(d) {
    const s = SELLOS[d.tipo];
    const cortesia = d.tipo === "intencion" && ["saludo", "despedida", "mas_detalles"].includes(d.intencion);
    if (!s || cortesia) return null;
    const fuentes = (d.fuentes || []).map((f) =>
      el("a", { class: "source", href: f.url, target: "_blank", rel: "noopener", title: `Abrir ${f.titulo} en upq.mx` },
        el("span", {}, f.titulo), el("i", { html: svg("externo"), "aria-hidden": "true" })));
    return el("div", { class: "sello" + (s.rojo ? " sello--rojo" : "") },
      el("span", { class: "sello__tipo" }, s.texto), ...fuentes);
  }

  /** Crea el mensaje del asistente. Devuelve { nodo, texto, extras } para poder animarlo. */
  const fmtHora = (ms) => new Date(ms || Date.now()).toLocaleTimeString("es-MX", { hour: "2-digit", minute: "2-digit" });

  function mensajeAsistente(d, { id, animar, folio = 1, hora }) {
    const texto = el("div", { class: "msg__text" });
    let html = "";
    if (d.uso_contexto) html += `<p class="context-note">Seguí con el tema anterior.</p>`;
    if ((d.tipo === "busqueda" || d.tipo === "detalles") && d.titulo) html += `<span class="doc-title">${escapar(d.titulo)}</span>`;
    html += formatear(d.respuesta);
    if (d.restantes) html += `<p class="context-note">Escribe «más detalles» para ver más (${d.restantes} disponibles).</p>`;
    texto.innerHTML = html;

    const extras = el("div", { class: "msg__extras" });

    const sello = selloDe(d);
    if (sello) extras.append(sello);

    if (d.relacionados && d.relacionados.length) {
      const n = d.relacionados.length;
      const abierto = d.relacionados.some((r) => r.destacado);
      extras.append(el("details", { class: "related", open: abierto },
        el("summary", { html: `${svg("doc")}<span>Más información de documentos oficiales (${n})</span>${svg("chev").replace("<svg", '<svg class="chev"')}` }),
        el("div", { class: "related__list" }, d.relacionados.map((r) =>
          el("div", { class: "related__item" },
            el("span", { class: "related__title" }, r.titulo),
            el("span", { class: "related__text" }, r.texto),
            el("a", { class: "related__src", href: r.fuente_url, target: "_blank", rel: "noopener", html: `${escapar(r.fuente_titulo)} ${svg("externo")}` }))))));
    }

    const opinion = estado.opiniones[id];
    const btnArriba = el("button", { class: "icon-btn" + (opinion === 1 ? " is-on" : ""), "aria-label": "Útil", title: "Útil", html: svg("arriba") });
    const btnAbajo = el("button", { class: "icon-btn" + (opinion === -1 ? " is-on" : ""), "aria-label": "No útil", title: "No útil", html: svg("abajo") });
    const votar = (v) => {
      estado.opiniones[id] = estado.opiniones[id] === v ? 0 : v;
      almacen.guardar("upq.opiniones", estado.opiniones);
      btnArriba.classList.toggle("is-on", estado.opiniones[id] === 1);
      btnAbajo.classList.toggle("is-on", estado.opiniones[id] === -1);
      if (estado.opiniones[id]) avisar("¡Gracias por tu opinión!");
    };
    btnArriba.addEventListener("click", () => votar(1));
    btnAbajo.addEventListener("click", () => votar(-1));

    const acciones = el("div", { class: "actions" },
      el("button", { class: "icon-btn", "aria-label": "Copiar respuesta", title: "Copiar", html: svg("copiar"),
        onclick: async () => {
          try { await navigator.clipboard.writeText(texto.innerText); avisar("Respuesta copiada"); }
          catch { avisar("No se pudo copiar"); }
        } }),
      btnArriba, btnAbajo,
      estado.ajustes.detalles ? el("span", { class: "tech" }, detalleTecnico(d)) : null);
    const nodo = el("div", { class: `msg msg--bot msg--${d.tipo}` },
      el("div", { class: "msg__body" },
        el("div", { class: "msg__sheet" },
          el("div", { class: "folio" },
            el("span", { class: "folio__num" }, `Folio ${String(folio).padStart(3, "0")}`),
            el("span", { class: "folio__area" }, "Servicios Estudiantiles · UPQ"),
            el("time", { class: "folio__hora" }, fmtHora(hora))),
          texto, extras),
        acciones));

    if (animar) { extras.hidden = true; acciones.hidden = true; }
    return { nodo, texto, extras, acciones };
  }

  function detalleTecnico(d) {
    let s = `${d.intencion} · ${(d.confianza * 100).toFixed(0)}%`;
    if (d.similitud != null) s += ` · similitud ${d.similitud.toFixed(2)}`;
    if (d.rechazo != null) s += ` · fuera de tema ${(d.rechazo * 100).toFixed(0)}%`;
    return s;
  }

  function indicadorEscribiendo() {
    return el("div", { class: "msg msg--bot", id: "escribiendo" },
      el("div", { class: "msg__body" },
        el("div", { class: "msg__sheet" },
          el("div", { class: "typing", "aria-label": "El asistente está escribiendo" }, el("i"), el("i"), el("i")))));
  }

  function marcarUltimo() {
    dom.mensajes.querySelectorAll(".msg.is-last").forEach((n) => n.classList.remove("is-last"));
    const bots = dom.mensajes.querySelectorAll(".msg--bot");
    if (bots.length) bots[bots.length - 1].classList.add("is-last");
  }

  // ---------------------------------------------------------------- Envío
  async function enviar(texto) {
    texto = texto.trim();
    if (!texto || estado.enviando) return;
    estado.enviando = true;
    actualizarBoton();

    let c = conversacionActual();
    if (!c) {
      c = { id: Date.now().toString(36), titulo: texto.length > 48 ? texto.slice(0, 47) + "…" : texto,
            creada: Date.now(), actualizada: Date.now(), mensajes: [] };
      estado.conversaciones.unshift(c);
      estado.actual = c.id;
      dom.titulo.textContent = c.titulo;
    }
    dom.bienvenida.hidden = true;
    dom.mensajes.append(burbujaUsuario(texto));
    c.mensajes.push({ rol: "user", texto });
    c.actualizada = Date.now();
    guardarConversaciones();
    pintarHistorial();

    dom.entrada.value = "";
    autoAjustar();
    const escribiendo = indicadorEscribiendo();
    dom.mensajes.append(escribiendo);
    irAbajo();

    try {
      const [res] = await Promise.all([
        fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mensaje: texto, umbral: estado.ajustes.umbral, contexto: c.contexto || null }),
        }),
        esperar(reducirMovimiento ? 0 : 550),   // pausa breve para que se sienta natural
      ]);
      const datos = await res.json();
      if (!res.ok) throw new Error(datos.error || "Error del servidor");

      escribiendo.remove();
      const idMsg = `${c.id}-${c.mensajes.length}`;
      c.contexto = datos.contexto;              // memoria para el siguiente turno
      const hora = Date.now();
      c.mensajes.push({ rol: "bot", datos, hora });
      const folio = c.mensajes.filter((x) => x.rol === "bot").length;
      c.actualizada = Date.now();
      guardarConversaciones();

      const m = mensajeAsistente(datos, { id: idMsg, animar: true, folio, hora });
      dom.mensajes.append(m.nodo);
      marcarUltimo();
      irAbajo();
      await escribir(m.texto);
      m.extras.hidden = false;
      m.acciones.hidden = false;
      m.extras.querySelector(".sello")?.classList.add("is-stamping");   // el sello se estampa al terminar
      const rel = m.extras.querySelector(".related");
      if (rel) rel.style.animation = "fade 200ms ease";
      seguirAbajo();
    } catch (err) {
      escribiendo.remove();
      const reintentar = el("button", { class: "btn retry", html: `${svg("reintentar")} Reintentar`,
        onclick: () => { nodo.remove(); c.mensajes.pop(); dom.mensajes.lastElementChild?.remove(); enviar(texto); } });
      const nodo = el("div", { class: "msg msg--bot msg--error" },
          el("div", { class: "msg__body" },
          el("div", { class: "msg__text" }, "No pude conectar con el servidor del asistente. ¿Sigue corriendo app_web.py?"),
          reintentar));
      dom.mensajes.append(nodo);
      irAbajo();
      console.error(err);
    } finally {
      estado.enviando = false;
      actualizarBoton();
      pintarHistorial();
      if (matchMedia("(pointer: fine)").matches) dom.entrada.focus();
    }
  }

  // ---------------------------------------------------------------- Scroll
  const cercaDelFinal = () => dom.chat.scrollHeight - dom.chat.scrollTop - dom.chat.clientHeight < 120;
  function irAbajo() { dom.chat.scrollTo({ top: dom.chat.scrollHeight, behavior: reducirMovimiento ? "auto" : "smooth" }); }
  function seguirAbajo() { if (cercaDelFinal()) dom.chat.scrollTop = dom.chat.scrollHeight; }
  dom.chat.addEventListener("scroll", () => {
    dom.topbar.classList.toggle("is-scrolled", dom.chat.scrollTop > 4);
    dom.abajo.hidden = cercaDelFinal();
  });
  dom.abajo.addEventListener("click", irAbajo);

  // ---------------------------------------------------------------- Composer
  function autoAjustar() {
    // Vacía: altura natural de una línea. Con texto: crece hasta 180 px.
    dom.entrada.style.height = "";
    if (dom.entrada.value) dom.entrada.style.height = Math.min(dom.entrada.scrollHeight, 180) + "px";
    actualizarBoton();
  }
  function actualizarBoton() { dom.enviar.disabled = estado.enviando || !dom.entrada.value.trim(); }
  dom.entrada.addEventListener("input", autoAjustar);
  dom.entrada.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); enviar(dom.entrada.value); }
  });
  dom.form.addEventListener("submit", (e) => { e.preventDefault(); enviar(dom.entrada.value); });

  // ---------------------------------------------------------------- Menú móvil
  function abrirMenu() { dom.app.classList.add("menu-open"); dom.scrim.hidden = false; }
  function cerrarMenu() { dom.app.classList.remove("menu-open"); dom.scrim.hidden = true; }
  $("#btnMenu").addEventListener("click", abrirMenu);
  $("#btnCerrarMenu").addEventListener("click", cerrarMenu);
  dom.scrim.addEventListener("click", cerrarMenu);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") cerrarMenu(); });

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
    estado.opiniones = {};
    guardarConversaciones();
    almacen.guardar("upq.opiniones", {});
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
      el("section", { class: "indice__grupo" },
        el("h3", { class: "indice__titulo" }, g.grupo),
        el("ul", { class: "indice__lista" }, g.preguntas.map((p) =>
          el("li", {}, el("button", { class: "q", onclick: () => enviar(p) }, p)))))));
  }

  async function cargarInfo() {
    try {
      const res = await fetch("/api/info");
      estado.info = await res.json();
      $("#txtAlgoritmo").textContent = estado.info.algoritmo;
      $("#txtUmbralRec").textContent = estado.info.umbral.toFixed(2);
      const dl = (k, v) => el("div", {}, el("dt", {}, k), el("dd", {}, v));
      $("#infoModelo").replaceChildren(el("dl", { style: "display:contents" },
        dl("Algoritmo", estado.info.algoritmo),
        dl("Intenciones", String(estado.info.intenciones.length)),
        dl("Fragmentos oficiales", String(estado.info.fragmentos)),
        dl("Umbral de búsqueda", estado.info.umbral_busqueda.toFixed(2))));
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
  $("#btnNueva").addEventListener("click", nuevaConversacion);
  $("#btnNuevaTop").addEventListener("click", nuevaConversacion);
  dom.entrada.focus();
})();
