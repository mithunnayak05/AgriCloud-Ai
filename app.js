/**
 * AgroCloud AI – Frontend Utilities
 */

const CROP_PRESETS = {
  rice: { N: 85, P: 48, K: 40, temperature: 23.5, humidity: 82.0, ph: 6.4, rainfall: 230.0 },
  chickpea: { N: 40, P: 68, K: 80, temperature: 19.0, humidity: 17.5, ph: 7.3, rainfall: 80.0 },
  cotton: { N: 118, P: 46, K: 20, temperature: 24.0, humidity: 80.0, ph: 6.9, rainfall: 82.0 },
  apple: { N: 22, P: 132, K: 200, temperature: 22.5, humidity: 92.0, ph: 5.9, rainfall: 112.0 },
  maize: { N: 78, P: 48, K: 20, temperature: 22.4, humidity: 65.0, ph: 6.2, rainfall: 84.0 },
};

function fillCropPreset(key) {
  const preset = CROP_PRESETS[key];
  if (!preset) return;
  Object.entries(preset).forEach(([field, value]) => {
    const input = document.getElementById(`input_${field}`);
    if (input) {
      input.value = value;
    }
  });
}

function filterTable(inputId, tableId) {
  const query = (document.getElementById(inputId)?.value || "").toLowerCase().trim();
  const rows = document.querySelectorAll(`#${tableId} tbody tr`);
  rows.forEach((row) => {
    const text = row.textContent.toLowerCase();
    row.style.display = text.includes(query) ? "" : "none";
  });
}
