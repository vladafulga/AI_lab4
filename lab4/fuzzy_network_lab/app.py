import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Оценка загруженности сети", page_icon="🌐", layout="wide")

# ---------- Функции принадлежности ----------
def trimf(x, a, b, c):
    """Треугольная функция принадлежности."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if a == b:
        y = np.maximum(y, np.maximum((c - x) / (c - b), 0))
    elif b == c:
        y = np.maximum(y, np.maximum((x - a) / (b - a), 0))
    else:
        y = np.maximum(0, np.minimum((x - a) / (b - a), (c - x) / (c - b)))
    return np.clip(y, 0, 1)


def trapmf(x, a, b, c, d):
    """Трапециевидная функция принадлежности."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if a == b:
        left = np.ones_like(x)
    else:
        left = (x - a) / (b - a)
    if c == d:
        right = np.ones_like(x)
    else:
        right = (d - x) / (d - c)
    y = np.maximum(0, np.minimum(np.minimum(left, 1), right))
    return np.clip(y, 0, 1)


def membership(value, term):
    """Вычисляет степень принадлежности одного значения одному терму."""
    kind, points = term
    if kind == "tri":
        return float(trimf(np.array([value]), *points)[0])
    return float(trapmf(np.array([value]), *points)[0])


# Диапазоны и термы входных переменных
INPUTS = {
    "Загрузка канала (%)": {
        "range": (0, 100),
        "terms": {
            "низкая": ("trap", (0, 0, 20, 45)),
            "средняя": ("tri", (25, 50, 75)),
            "высокая": ("trap", (60, 80, 100, 100)),
        },
        "unit": "%",
    },
    "Задержка (мс)": {
        "range": (0, 500),
        "terms": {
            "малая": ("trap", (0, 0, 30, 90)),
            "средняя": ("tri", (50, 150, 250)),
            "большая": ("trap", (180, 300, 500, 500)),
        },
        "unit": "мс",
    },
    "Доля ошибок (%)": {
        "range": (0, 10),
        "terms": {
            "низкая": ("trap", (0, 0, 0.5, 2)),
            "средняя": ("tri", (1, 4, 7)),
            "высокая": ("trap", (5, 7.5, 10, 10)),
        },
        "unit": "%",
    },
}

# Выходная переменная: индекс состояния сети от 0 до 100
OUTPUT_TERMS = {
    "нормальное": ("trap", (0, 0, 20, 40)),
    "перегруженное": ("tri", (25, 50, 75)),
    "критическое": ("trap", (60, 80, 100, 100)),
}
OUTPUT_X = np.linspace(0, 100, 1001)

# Правила: (условия, оператор, заключение, пояснение)
# Каждое условие записывается как (имя входной переменной, лингвистический терм).
RULES = [
    ([("Загрузка канала (%)", "низкая"), ("Задержка (мс)", "малая")], "AND", "нормальное",
     "Если загрузка низкая И задержка малая, то сеть работает нормально."),
    ([("Загрузка канала (%)", "низкая"), ("Доля ошибок (%)", "низкая")], "AND", "нормальное",
     "Если загрузка низкая И ошибок мало, то сеть работает нормально."),
    ([("Задержка (мс)", "малая"), ("Доля ошибок (%)", "низкая")], "AND", "нормальное",
     "Если задержка малая И ошибок мало, то сеть работает нормально."),
    ([("Загрузка канала (%)", "средняя"), ("Задержка (мс)", "средняя")], "AND", "перегруженное",
     "Если загрузка средняя И задержка средняя, то сеть перегружена."),
    ([("Загрузка канала (%)", "высокая"), ("Задержка (мс)", "средняя")], "AND", "перегруженное",
     "Если загрузка высокая И задержка средняя, то сеть перегружена."),
    ([("Загрузка канала (%)", "средняя"), ("Задержка (мс)", "большая")], "AND", "перегруженное",
     "Если загрузка средняя И задержка большая, то сеть перегружена."),
    ([("Загрузка канала (%)", "высокая"), ("Доля ошибок (%)", "низкая")], "AND", "перегруженное",
     "Если загрузка высокая И ошибок мало, то сеть перегружена."),
    ([("Загрузка канала (%)", "высокая"), ("Задержка (мс)", "большая")], "AND", "критическое",
     "Если загрузка высокая И задержка большая, то состояние сети критическое."),
    ([("Загрузка канала (%)", "высокая"), ("Доля ошибок (%)", "высокая")], "AND", "критическое",
     "Если загрузка высокая И ошибок много, то состояние сети критическое."),
    ([("Задержка (мс)", "большая"), ("Доля ошибок (%)", "высокая")], "AND", "критическое",
     "Если задержка большая И ошибок много, то состояние сети критическое."),
    ([("Загрузка канала (%)", "средняя"), ("Доля ошибок (%)", "высокая")], "AND", "критическое",
     "Если загрузка средняя И ошибок много, то состояние сети критическое."),
    ([("Задержка (мс)", "большая"), ("Доля ошибок (%)", "средняя")], "OR", "перегруженное",
     "Если задержка большая ИЛИ ошибок умеренно много, то сеть перегружена."),
    ([("Задержка (мс)", "большая"), ("Доля ошибок (%)", "высокая")], "OR", "критическое",
 "Если задержка большая ИЛИ ошибок много, то состояние сети критическое."),
]


def calculate(inputs):
    """Полный вывод Мамдани: фаззификация, правила, импликация, агрегация, центроид."""
    # 1. Фаззификация
    degrees = {}
    for variable, value in inputs.items():
        degrees[variable] = {
            term_name: membership(value, term_def)
            for term_name, term_def in INPUTS[variable]["terms"].items()
        }

    # 2–3. Вычисление силы правил и агрегация выходных множеств (max-min)
    aggregated = np.zeros_like(OUTPUT_X)
    activated_rules = []

    for conditions, operator, conclusion, description in RULES:
        values = [degrees[var][term] for var, term in conditions]
        strength = min(values) if operator == "AND" else max(values)

        if strength > 0:
            kind, points = OUTPUT_TERMS[conclusion]
            consequent = (trimf(OUTPUT_X, *points) if kind == "tri"
                          else trapmf(OUTPUT_X, *points))
            # Импликация Мамдани: min; агрегация всех правил: max
            clipped = np.minimum(strength, consequent)
            aggregated = np.maximum(aggregated, clipped)
            activated_rules.append({
                "description": description,
                "strength": strength,
                "conclusion": conclusion,
            })

    # 4. Дефаззификация методом центра тяжести (центроида)
    area = np.sum(aggregated)
    if area == 0:
        return degrees, activated_rules, aggregated, None
    crisp = float(np.sum(OUTPUT_X * aggregated) / area)
    return degrees, activated_rules, aggregated, crisp


def plot_membership(variable, config, selected_value):
    x_min, x_max = config["range"]
    x = np.linspace(x_min, x_max, 500)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for name, (kind, points) in config["terms"].items():
        y = trimf(x, *points) if kind == "tri" else trapmf(x, *points)
        ax.plot(x, y, linewidth=2, label=name.capitalize())
    ax.axvline(selected_value, linestyle="--", linewidth=1.5, label="Введённое значение")
    ax.set_title(variable)
    ax.set_xlabel(config["unit"])
    ax.set_ylabel("Степень принадлежности")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_output(aggregated, crisp):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for name, (kind, points) in OUTPUT_TERMS.items():
        y = trimf(OUTPUT_X, *points) if kind == "tri" else trapmf(OUTPUT_X, *points)
        ax.plot(OUTPUT_X, y, linewidth=1.8, label=name.capitalize())
    ax.fill_between(OUTPUT_X, aggregated, alpha=0.25, label="Агрегированный результат")
    if crisp is not None:
        ax.axvline(crisp, linestyle="--", linewidth=2, label=f"Центроид: {crisp:.2f}")
    ax.set_title("Выходная переменная — состояние сети")
    ax.set_xlabel("Индекс состояния (0–100)")
    ax.set_ylabel("Степень принадлежности")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def interpretation(value):
    if value < 40:
        return ("Нормальное состояние", "success",
                "Сеть работает стабильно. Продолжайте обычный мониторинг.")
    if value < 65:
        return ("Перегруженное состояние", "warning",
                "Возможна повышенная нагрузка. Проверьте активные подключения и распределение трафика.")
    return ("Критическое состояние", "error",
            "Есть признаки серьёзных проблем. Проверьте сетевое оборудование, потери пакетов и возможность увеличения пропускной способности.")


st.title("Нечёткая система оценки загруженности компьютерной сети")
st.write("Модель Мамдани оценивает состояние сети по загрузке канала, задержке и доле ошибок передачи.")

with st.expander("Как пользоваться приложением", expanded=False):
    st.write("Введите три показателя в допустимых диапазонах и нажмите **Рассчитать состояние сети**. "
             "Программа выполнит фаззификацию, активирует правила Мамдани, агрегирует выходные множества "
             "и рассчитает итоговый индекс методом центроида.")

st.subheader("1. Входные параметры")
with st.form("network_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        util_text = st.text_input("Загрузка канала (%)", value="55", help="Допустимый диапазон: 0–100")
    with col2:
        latency_text = st.text_input("Задержка (мс)", value="120", help="Допустимый диапазон: 0–500")
    with col3:
        errors_text = st.text_input("Доля ошибок (%)", value="1.5", help="Допустимый диапазон: 0–10")
    submitted = st.form_submit_button("Рассчитать состояние сети", type="primary", use_container_width=True)

if submitted:
    raw_values = {
        "Загрузка канала (%)": (util_text, 0, 100),
        "Задержка (мс)": (latency_text, 0, 500),
        "Доля ошибок (%)": (errors_text.replace(",", "."), 0, 10),
    }
    inputs = {}
    errors = []
    for name, (raw, minimum, maximum) in raw_values.items():
        try:
            value = float(raw.replace(",", "."))
            if not np.isfinite(value):
                raise ValueError
            if not minimum <= value <= maximum:
                errors.append(f"«{name}»: значение должно быть от {minimum} до {maximum}.")
            else:
                inputs[name] = value
        except (ValueError, AttributeError):
            errors.append(f"«{name}»: введите корректное числовое значение.")

    if errors:
        for message in errors:
            st.error(message)
    elif len(inputs) == 3:
        degrees, active, aggregated, result = calculate(inputs)
        if result is None:
            st.error("Не удалось получить результат: ни одно правило не активировалось. Проверьте входные данные и базу правил.")
        else:
            st.session_state["last_result"] = {
                "inputs": inputs, "degrees": degrees, "active": active,
                "aggregated": aggregated, "result": result
            }

# Показываем последний рассчитанный результат и при повторных взаимодействиях
if "last_result" in st.session_state:
    data = st.session_state["last_result"]
    result = data["result"]
    title, status, recommendation = interpretation(result)

    st.divider()
    st.subheader("2. Результат нечеткого вывода")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Индекс состояния сети", f"{result:.2f} / 100")
    with c2:
        if status == "success":
            st.success(f"**{title}**\n\n{recommendation}")
        elif status == "warning":
            st.warning(f"**{title}**\n\n{recommendation}")
        else:
            st.error(f"**{title}**\n\n{recommendation}")

    st.subheader("3. Фаззификация входных переменных")
    st.caption("Одно значение может одновременно иметь ненулевую степень принадлежности нескольким термам.")
    cols = st.columns(3)
    for (variable, config), col in zip(INPUTS.items(), cols):
        with col:
            st.markdown(f"**{variable}**")
            st.pyplot(plot_membership(variable, config, data["inputs"][variable]))
            for term, degree in data["degrees"][variable].items():
                st.write(f"{term.capitalize()}: **{degree:.3f}**")

    st.subheader("4. Агрегация и дефаззификация")
    st.pyplot(plot_output(data["aggregated"], result), use_container_width=True)

    st.subheader("5. Активированные правила")
    st.write(f"Активировано правил: **{len(data['active'])} из {len(RULES)}**")
    if data["active"]:
        for item in sorted(data["active"], key=lambda x: x["strength"], reverse=True):
            st.write(f"- **{item['strength']:.3f}** — {item['description']}")
    else:
        st.info("При этих входных данных ни одно правило не активировалось.")

    with st.expander("Показать все правила системы"):
        for index, rule in enumerate(RULES, start=1):
            st.write(f"{index}. {rule[3]}")

st.divider()
st.caption(f"Лабораторная работа: нечеткая система Мамдани • Всего правил: {len(RULES)} • "
           "Метод дефаззификации: центроид")
