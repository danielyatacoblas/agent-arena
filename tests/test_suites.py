from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from arena.evals.models import SUITES, EvalTask, Suite
from arena.evals.scorers import run_checks
from arena.evals.suites import SuiteError, datasets_root, load_suite, load_suites, select_tasks, suite_hash
from arena.trace.schema import RunTrace

EXPECTED_COUNTS = {"agente": 20, "extraccion": 30, "rag": 20, "instrucciones": 30}


@pytest.fixture(scope="module")
def suites() -> list[Suite]:
    return load_suites()


def text_run(task: EvalTask, text: str) -> RunTrace:
    return RunTrace(
        run_id="r",
        task_id=task.id,
        provider="fake",
        model_id="fake",
        source="synthetic",
        started_at=0.0,
        ended_at=1.0,
        status="ok",
        final_text=text,
    )


def difficulty(task: EvalTask) -> str:
    return next(t for t in task.tags if t.startswith("dificultad:"))


def failures(task: EvalTask, text: str) -> list[str]:
    return [f"{r.name}: {r.detail}" for r in run_checks(task, text_run(task, text)) if not r.passed]


# --- estructura ---------------------------------------------------------------------


def test_four_suites_hundred_tasks(suites: list[Suite]) -> None:
    assert [s.name for s in suites] == list(SUITES)
    assert {s.name: len(s.tasks) for s in suites} == EXPECTED_COUNTS
    ids = [t.id for s in suites for t in s.tasks]
    assert len(ids) == len(set(ids)) == 100


def test_ids_and_suite_names(suites: list[Suite]) -> None:
    for suite in suites:
        for n, task in enumerate(suite.tasks, start=1):
            assert task.id == f"{suite.name}-{n:03d}"
            assert task.suite == suite.name


def test_splits_balanced_by_difficulty(suites: list[Suite]) -> None:
    for suite in suites:
        splits = Counter(t.split for t in suite.tasks)
        assert splits["dev"] == splits["test"] == len(suite.tasks) // 2
        by_level = Counter((difficulty(t), t.split) for t in suite.tasks)
        for level in {difficulty(t) for t in suite.tasks}:
            assert by_level[(level, "dev")] == by_level[(level, "test")], (suite.name, level)


def test_suite_composition(suites: list[Suite]) -> None:
    by_name = {s.name: s for s in suites}
    agente = by_name["agente"].tasks
    assert {t.env for t in agente} == {"reservas", "inventario", "tickets"}
    assert sum(1 for t in agente if t.faults) == 6
    assert sum(1 for t in agente if t.rubric) == 5
    assert all({"env_state", "tool_called", "status_ok"} <= {c.type for c in t.checks} for t in agente)
    extraccion = by_name["extraccion"].tasks
    assert all(t.rubric is None and t.expected is not None for t in extraccion)
    assert all({"json_schema", "field_equals"} <= {c.type for c in t.checks} for t in extraccion)
    rag = by_name["rag"].tasks
    assert all(t.rubric and t.retrieval is not None and t.retrieval.k == 3 for t in rag)
    assert all("fact" in {c.type for c in t.checks} for t in rag)
    assert sum(1 for t in rag if "sin_respuesta" in t.tags) == 3
    instrucciones = by_name["instrucciones"].tasks
    assert sum(1 for t in instrucciones if t.rubric) == 10
    assert all(t.env == "none" for t in extraccion + rag + instrucciones)


def test_hash_is_stable_and_content_sensitive(suites: list[Suite]) -> None:
    again = load_suites()
    assert [s.version_hash for s in suites] == [s.version_hash for s in again]
    assert all(re.fullmatch(r"sha256:[0-9a-f]{64}", s.version_hash) for s in suites)
    tasks = list(suites[0].tasks)
    changed = [tasks[0].model_copy(update={"prompt": tasks[0].prompt + " "}), *tasks[1:]]
    assert suite_hash(changed) != suites[0].version_hash
    assert suite_hash(tasks) == suites[0].version_hash


# --- selección ---------------------------------------------------------------------


def test_select_tasks(suites: list[Suite]) -> None:
    everything = select_tasks(suites)
    assert len(everything) == 100
    assert everything[0].id == "agente-001"
    dev = select_tasks(suites, split="dev")
    assert len(dev) == 50
    assert all(t.split == "dev" for t in dev)
    limited = select_tasks(suites, split="test", limit_per_suite=2)
    assert [t.id for t in limited][:2] == ["agente-002", "agente-004"]
    assert len(limited) == 8
    picked = select_tasks(suites, ids=["rag-002", "agente-003"])
    assert [t.id for t in picked] == ["agente-003", "rag-002"]
    with pytest.raises(SuiteError, match="desconocidos"):
        select_tasks(suites, ids=["nope-001"])


# --- validación y raíz -------------------------------------------------------------


def write_suite(root: Path, name: str, tasks: list[dict[str, Any]]) -> None:
    (root / "suites").mkdir(parents=True, exist_ok=True)
    (root / "suites" / f"{name}.yaml").write_text(json.dumps({"suite": name, "tasks": tasks}), encoding="utf-8")


def test_validation_errors(tmp_path: Path) -> None:
    base = {"system": "s", "prompt": "p"}
    write_suite(tmp_path, "dup", [{"id": "a", **base}, {"id": "a", **base}])
    with pytest.raises(SuiteError, match="repetido"):
        load_suite("dup", tmp_path)
    write_suite(tmp_path, "env", [{"id": "a", "env": "marte", **base}])
    with pytest.raises(SuiteError, match="entorno"):
        load_suite("env", tmp_path)
    write_suite(tmp_path, "chk", [{"id": "a", "checks": [{"type": "magia"}], **base}])
    with pytest.raises(SuiteError, match="check"):
        load_suite("chk", tmp_path)
    write_suite(tmp_path, "otra", [{"id": "a", "suite": "rag", **base}])
    with pytest.raises(SuiteError, match="declara"):
        load_suite("otra", tmp_path)
    with pytest.raises(SuiteError, match="no existe"):
        load_suite("fantasma", tmp_path)


def test_datasets_root_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_suite(tmp_path, "mini", [{"id": "mini-001", "system": "s", "prompt": "p"}])
    monkeypatch.setenv("ARENA_DATASETS", str(tmp_path))
    assert datasets_root() == tmp_path
    suite = load_suite("mini")
    assert suite.tasks[0].suite == "mini"
    monkeypatch.delenv("ARENA_DATASETS")
    assert (datasets_root() / "suites" / "agente.yaml").is_file()


# --- las respuestas correctas pasan los checks -----------------------------------


def test_extraccion_expected_passes_all_checks(suites: list[Suite]) -> None:
    suite = next(s for s in suites if s.name == "extraccion")
    for task in suite.tasks:
        assert not failures(task, json.dumps(task.expected, ensure_ascii=False)), task.id
        assert failures(task, "{}"), task.id


def test_rag_reference_answers_pass(suites: list[Suite]) -> None:
    suite = next(s for s in suites if s.name == "rag")
    for task in suite.tasks:
        parts: list[str] = []
        for check in task.checks:
            if check.type == "fact":
                parts.append(str(check.params["variants"][0]))
            elif check.type == "contains":
                parts.append(f"[{check.params['values'][0]}#1]")
        assert not failures(task, " ".join(parts)), task.id
        assert failures(task, "No sé."), task.id


INSTRUCCIONES_OK = {
    1: "¡Bienvenidos a nuestra panadería! Aquí el pan sale calentito cada mañana y los vecinos son parte "
    "de la familia.",
    2: "- Apaga las luces que no usas.\n- Desconecta los cargadores cuando no estén en uso.\n"
    "- Aprovecha la luz natural durante el día.",
    3: '{"ciudad": "Lima", "pais": "Perú"}',
    4: "Estimado vecino: lo invitamos a la reunión del barrio este sábado a las 10:00 en el parque.",
    5: "El mar es un espejo inmenso que respira con cada ola.",
    6: "Una contraseña segura es larga, mezcla letras, números y símbolos, y no usa datos personales ni palabras "
    "comunes que otros puedan adivinar.",
    7: "2026-12-07",
    8: "Leer nos abre puertas",
    9: "1. Mango\n2. Piña\n3. Papaya\n4. Maracuyá\n5. Plátano",
    10: "Hola, le recordamos con gusto que su cita es mañana a las 10:00. Si necesita cambiarla, avísenos.",
    11: "Usar bicicleta en la ciudad tiene muchos beneficios para la salud y para el entorno. Pedalear todos los días "
    "fortalece el corazón, mejora el ánimo y ayuda a mantener un peso saludable. Además, la bicicleta no contamina "
    "el aire, ocupa poco espacio y reduce el tráfico en las horas punta. También permite ahorrar dinero en pasajes "
    "y combustible, y convierte cada trayecto en un momento para disfrutar del barrio y de sus calles.",
    12: '{"pasos": ["Hervir agua", "Poner la bolsita en la taza", "Verter el agua", "Esperar tres minutos"]}',
    13: "Estimados señores:\n\nLes escribimos para solicitar una cotización de 50 sillas de oficina, con precio "
    "unitario, plazo de entrega y condiciones de pago.\n\nQuedamos atentos a su respuesta.\n\nAtentamente,\n"
    "Área de Compras",
    14: "¿Cuál es el horario del gimnasio?\n¿Cuánto cuesta la membresía mensual?\n¿Hay clases para principiantes?",
    15: "Un municipio administra los servicios públicos de una ciudad, como la limpieza, los parques y la seguridad. "
    "También otorga licencias y cobra los tributos locales para financiar esas tareas.",
    16: "Le pedimos disculpas por la demora de dos días en la entrega de su pedido; fue un error nuestro. Para "
    "compensarlo, le ofrecemos un descuento del 10% en su próxima compra. Gracias por su paciencia.",
    17: "* Pan\n* Leche\n* Huevos\n* Arroz\nTotal de productos: 4",
    18: "bienvenidos al taller de cocina, hoy vamos a preparar juntos un plato rico y sencillo.",
    19: "Reciclar es darles una nueva vida a las cosas que ya usaste. Por ejemplo, una botella de plástico puede "
    "convertirse en un juguete. Para ayudar, separa el papel, el plástico y el vidrio en tachos distintos.",
    20: '{"titulo": "Huertos urbanos en casa", "etiquetas": ["huertos", "ciudad", "plantas"]}',
    21: "Sol de la mañana\nOro sobre los techos\nLuz que despierta al barrio",
    22: "# Ciclopaseo dominical\n- Domingo de 7:00 a 12:00.\n- La avenida se cierra a los autos.\n"
    "- Trae tu casco y agua.\nMás información: en la web de la municipalidad.",
    23: '[{"dia": "lunes", "actividad": "yoga"}, {"dia": "miercoles", "actividad": "natación"}, '
    '{"dia": "viernes", "actividad": "baile"}]',
    24: "El agua potable es un recurso indispensable para la vida diaria de las familias. Gracias a ella podemos "
    "cocinar, beber y mantener la higiene en casa. Por eso es importante cuidar las tuberías, reparar las fugas a "
    "tiempo y no desperdiciar el agua cuando nos lavamos los dientes o regamos el jardín.",
    25: "Entiendo su molestia y lamento que haya perdido su conexión. Ya revisé su caso y puedo reubicarlo en el "
    "próximo vuelo disponible sin costo adicional. ¿Desea que lo reserve ahora?",
    26: "1. Reúne tu DNI y el carné de vacunas del perro.\n2. Acércate a la municipalidad o entra a su web.\n"
    "3. Llena el formulario de registro canino.\n4. Recibe la placa con código QR.",
    27: "La biblioteca abre el martes a las diez y cierra a las siete.",
    28: "Cené en El Fogón de Ana y la carne a la parrilla llegó jugosa. El servicio fue atento, aunque la espera fue "
    "algo larga. Calificación: 4/5.",
    29: "Aviso: el 2026-12-10 habrá corte de agua de 09:00 a 13:00. Les recomendamos guardar agua con anticipación. "
    "Gracias por su comprensión.",
    30: '{"respuesta": "Hola, los domingos no abrimos. Te esperamos de lunes a sábado con gusto.", '
    '"abre_domingo": false}',
}

INSTRUCCIONES_MAL = {
    2: "Consejos: apaga luces, desconecta cargadores y usa luz natural.",
    3: 'Claro: {"ciudad": "Lima", "pais": "Perú"}',
    14: "1. ¿Horario?\n2. ¿Precio?\n3. ¿Clases?",
    18: "Bienvenidos al Taller de cocina, hoy vamos a preparar juntos un plato rico y sencillo.",
    21: "Sol\nLuna\nOro",
    24: "El agua es vida. Cuida el agua. Ahorra agua en casa siempre que puedas, cada gota cuenta mucho.",
    26: "1. Reúne tu DNI, el carné de vacunas del perro, una foto reciente y un recibo de luz o agua.\n"
    "2. Ve.\n3. Llena.\n4. Recibe.",
    30: '{"respuesta": "Sí abrimos", "abre_domingo": true}',
}


def test_instrucciones_reference_answers(suites: list[Suite]) -> None:
    suite = next(s for s in suites if s.name == "instrucciones")
    assert set(INSTRUCCIONES_OK) == set(range(1, len(suite.tasks) + 1))
    for n, task in enumerate(suite.tasks, start=1):
        assert not failures(task, INSTRUCCIONES_OK[n]), (task.id, failures(task, INSTRUCCIONES_OK[n]))
    for n, text in INSTRUCCIONES_MAL.items():
        assert failures(suite.tasks[n - 1], text), suite.tasks[n - 1].id
