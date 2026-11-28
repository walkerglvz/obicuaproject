import datetime
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial",
    page_icon="⚙️",
    layout="wide",
)

ESTADOS_INFO = {
    0: {
        "label": "Operación Normal",
        "descripcion": "Parámetros dentro de rango estable.",
        "alert_fn": st.success,
    },
    1: {
        "label": "Mantenimiento Preventivo",
        "descripcion": "Desgaste moderado; requiere revisión programada.",
        "alert_fn": st.warning,
    },
    2: {
        "label": "Fallo Crítico",
        "descripcion": "Riesgo inminente de avería; requiere paro inmediato.",
        "alert_fn": st.error,
    },
}

MODELOS_CHAT_GROQ = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def cargar_modelo():
    return joblib.load(BASE_DIR / "modelo_mantenimiento.pkl")


def obtener_api_key() -> Optional[str]:
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
        return key.strip() if key else None
    except Exception:
        return None


def generar_dictamen_o_ot(
    modelo_groq: str,
    estado: int,
    temp: float,
    vib: float,
    horas: float,
    presion: float,
    probabilidades: dict[int, float],
) -> tuple[str | None, str | None]:
    api_key = obtener_api_key()
    if not api_key:
        return (
            None,
            "No se encontró `GROQ_API_KEY` en `st.secrets`. Se muestra únicamente el diagnóstico del modelo ML.",
        )

    try:
        client = Groq(api_key=api_key)

        system_prompt = (
            "Eres el Jefe de Mantenimiento Industrial de una planta de manufactura automatizada. "
            "Responde siempre en español técnico, claro y directo. "
            "Si el estado operativo es 0, emite únicamente un dictamen breve de monitoreo preventivo. "
            "Si el estado operativo es 1 o 2, genera una Orden de Trabajo en formato Markdown que incluya "
            "obligatoriamente: Folio, Diagnóstico, 3 Acciones Técnicas y Equipo de Seguridad (EPP)."
        )

        folio = f"OT-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        user_prompt = (
            f"Folio sugerido: {folio}\n"
            f"Estado predicho: {estado} ({ESTADOS_INFO[estado]['label']})\n"
            f"Probabilidades: {probabilidades}\n"
            f"Lecturas actuales: temperatura={temp} °C, vibracion={vib} mm/s, "
            f"horas_operacion={horas} hrs, presion={presion} PSI."
        )

        respuesta = client.chat.completions.create(
            model=modelo_groq,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        contenido = respuesta.choices[0].message.content
        return contenido, None

    except Exception as exc:
        return None, f"Error al consultar la API de Groq ({type(exc).__name__}): {exc}"


modelo = cargar_modelo()

st.title("⚙️ Sistema Híbrido de Mantenimiento Predictivo")
st.caption("Telemetría de sensores, clasificación multiclase con Random Forest y asistencia técnica con Groq.")

st.sidebar.header("🎛️ Lecturas de Sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", min_value=30.0, max_value=120.0, value=60.0, step=0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", min_value=0.0, max_value=15.0, value=1.5, step=0.1)
horas = st.sidebar.number_input("Horas de operación (hrs)", min_value=0.0, max_value=10000.0, value=300.0, step=10.0)
presion = st.sidebar.slider("Presión (PSI)", min_value=50.0, max_value=180.0, value=92.0, step=0.5)

modelo_seleccionado = st.sidebar.selectbox("Modelo Groq", options=MODELOS_CHAT_GROQ, index=0)
regenerar_ia = st.sidebar.button("🔄 Regenerar Dictamen / OT")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

entrada = pd.DataFrame(
    [{
        "temperatura_c": temperatura,
        "vibracion_mms": vibracion,
        "horas_operacion": horas,
        "presion_psi": presion,
    }]
)
prediccion = int(modelo.predict(entrada)[0])
probas_raw = modelo.predict_proba(entrada)[0]

clases_modelo = list(modelo.classes_)
prob_por_clase = {
    int(clase): float(prob)
    for clase, prob in zip(clases_modelo, probas_raw)
}

info_estado = ESTADOS_INFO.get(prediccion, ESTADOS_INFO[0])
prob_actual = prob_por_clase.get(prediccion, 0.0) * 100

st.subheader("📡 Diagnóstico del Modelo ML")
info_estado["alert_fn"](
    f"**Estado {prediccion} — {info_estado['label']}** ({prob_actual:.1f}% de probabilidad): {info_estado['descripcion']}"
)

st.markdown("**Probabilidades por clase (`predict_proba`):**")
p_cols = st.columns(3)
for idx, estado_id in enumerate([0, 1, 2]):
    p_val = prob_por_clase.get(estado_id, 0.0) * 100
    p_cols[idx].metric(
        f"Estado {estado_id} · {ESTADOS_INFO[estado_id]['label']}",
        f"{p_val:.1f}%",
    )

st.divider()
st.subheader("🤖 Dictamen / Orden de Trabajo (Groq)")

firma_consulta = (modelo_seleccionado, prediccion, temperatura, vibracion, horas, presion)
if regenerar_ia or st.session_state.get("firma_groq") != firma_consulta:
    texto_ia, aviso_ia = generar_dictamen_o_ot(
        modelo_groq=modelo_seleccionado,
        estado=prediccion,
        temp=temperatura,
        vib=vibracion,
        horas=horas,
        presion=presion,
        probabilidades={k: round(v * 100, 1) for k, v in prob_por_clase.items()},
    )
    st.session_state["firma_groq"] = firma_consulta
    st.session_state["resultado_groq"] = (texto_ia, aviso_ia)
else:
    texto_ia, aviso_ia = st.session_state.get("resultado_groq", (None, None))

if aviso_ia:
    st.info(aviso_ia)

if texto_ia:
    st.markdown(texto_ia)