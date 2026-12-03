"use strict";

const filters = document.querySelector("#benchmark-filters");
const benchmarkTable = document.querySelector("#native-table");

if (filters && benchmarkTable) {
  const category = filters.querySelector("select");
  const search = filters.querySelector("input");
  const count = filters.querySelector("output");
  const rows = Array.from(benchmarkTable.querySelectorAll("tr[data-modality]"));
  const empty = benchmarkTable.querySelector(".empty-row");

  function filterBenchmarks() {
    const query = search.value.trim().toLowerCase();
    let matches = 0;
    for (const row of rows) {
      const matchesCategory = category.value === "all" || row.dataset.modality.split(" ").includes(category.value);
      const matchesQuery = row.textContent.toLowerCase().includes(query) || row.dataset.suite.includes(query);
      row.hidden = !matchesCategory || !matchesQuery;
      if (!row.hidden) matches += 1;
    }
    empty.hidden = matches !== 0;
    count.value = `显示 ${matches} / ${rows.length} 个分片`;
  }

  category.addEventListener("change", filterBenchmarks);
  search.addEventListener("input", filterBenchmarks);
  filters.addEventListener("submit", (event) => event.preventDefault());
  filters.hidden = false;
  filterBenchmarks();
}

for (const sample of document.querySelectorAll(".code-sample")) {
  const code = sample.querySelector("code");
  const button = sample.querySelector(".copy-button");
  if (!code || !button) continue;
  let resetLabel;
  button.hidden = false;
  sample.classList.add("with-copy");
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent.trim());
      button.textContent = "已复制";
    } catch {
      const selection = window.getSelection();
      if (selection) {
        const range = document.createRange();
        range.selectNodeContents(code);
        selection.removeAllRanges();
        selection.addRange(range);
      }
      button.textContent = "已选中";
    }
    clearTimeout(resetLabel);
    resetLabel = setTimeout(() => { button.textContent = "复制"; }, 1800);
  });
}
