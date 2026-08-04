const PERSONAL_FIELDS = ["age", "sex"];
const GAUGE_CIRCUMFERENCE = 364;

const RISK_COPY = {
  low: { label: "خطر منخفض", color: "#1F7A6C",
    message: "المؤشرات المدخلة قريبة من الحالات اللي صنّفها النموذج بخطر منخفض. استمر في نمط حياة صحي ومتابعة دورية." },
  medium: { label: "خطر متوسط", color: "#C8862A",
    message: "في بعض المؤشرات اللي بتزوّد نسبة الخطر. يُفضّل مراجعة دكتور قلب لعمل فحص شامل." },
  high: { label: "خطر مرتفع", color: "#C63F2E",
    message: "المؤشرات المدخلة قريبة من الحالات اللي صنّفها النموذج بخطر مرتفع. ننصح بشدة بمراجعة دكتور قلب في أقرب وقت." },
};

async function loadSchema() {
  const res = await fetch("/api/schema");
  const schema = await res.json();
  const personalWrap = document.getElementById("fields-personal");
  const clinicalWrap = document.getElementById("fields-clinical");

  schema.fields.forEach((field) => {
    const wrap = PERSONAL_FIELDS.includes(field.name) ? personalWrap : clinicalWrap;
    wrap.appendChild(buildField(field));
  });
}

function buildField(field) {
  const container = document.createElement("div");
  container.className = "field";

  const label = document.createElement("label");
  label.setAttribute("for", field.name);
  label.textContent = field.label;
  container.appendChild(label);

  let input;
  if (field.type === "select") {
    input = document.createElement("select");
    field.options.forEach((opt) => {
      const optionEl = document.createElement("option");
      optionEl.value = opt.value;
      optionEl.textContent = opt.label;
      input.appendChild(optionEl);
    });
    if (field.default !== undefined) input.value = field.default;
  } else {
    input = document.createElement("input");
    input.type = "number";
    input.min = field.min;
    input.max = field.max;
    input.step = field.step || 1;
    input.value = field.default ?? "";
    input.placeholder = `${field.min} - ${field.max}`;
  }
  input.id = field.name;
  input.name = field.name;
  input.required = true;
  container.appendChild(input);

  if (field.help) {
    const hint = document.createElement("span");
    hint.className = "hint";
    hint.textContent = field.help;
    container.appendChild(hint);
  }
  return container;
}

function collectPayload(form) {
  const data = {};
  const formData = new FormData(form);
  for (const [key, value] of formData.entries()) {
    data[key] = value;
  }
  return data;
}

function showResult(probability, riskLevel) {
  const resultSection = document.getElementById("result");
  resultSection.hidden = false;
  resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });

  const pct = Math.round(probability * 100);
  document.getElementById("prob-value").textContent = `${pct}%`;

  const gaugeFill = document.getElementById("gauge-fill");
  const copy = RISK_COPY[riskLevel];
  gaugeFill.style.stroke = copy.color;
  requestAnimationFrame(() => {
    gaugeFill.style.strokeDashoffset = String(GAUGE_CIRCUMFERENCE * (1 - probability));
  });

  const badge = document.getElementById("risk-badge");
  badge.className = `risk-badge ${riskLevel}`;
  badge.textContent = copy.label;

  document.getElementById("result-message").textContent = copy.message;
}

async function handleSubmit(event) {
  event.preventDefault();
  const form = event.target;
  const errorEl = document.getElementById("form-error");
  const submitBtn = document.getElementById("submit-btn");
  errorEl.textContent = "";

  if (!form.checkValidity()) {
    errorEl.textContent = "من فضلك كمّل كل الحقول المطلوبة.";
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "بيتم الحساب...";

  try {
    const payload = collectPayload(form);
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      errorEl.textContent = data.error || "حصل خطأ، حاول تاني.";
      return;
    }
    showResult(data.probability, data.risk_level);
  } catch (err) {
    errorEl.textContent = "في مشكلة في الاتصال بالسيرفر.";
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "احسب النتيجة";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  loadSchema();
  document.getElementById("risk-form").addEventListener("submit", handleSubmit);
});
