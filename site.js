const paperFilters = document.querySelector(".paper-filters");
const papers = Array.from(document.querySelectorAll("#publication-list > li"));
const filterStatus = document.querySelector("#filter-status");

function filterPublications(topic) {
  let visibleCount = 0;

  for (const paper of papers) {
    const matches = topic === "all" || paper.dataset.topic === topic;
    paper.hidden = !matches;
    if (matches) visibleCount += 1;
  }

  for (const button of paperFilters.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.filter === topic));
  }

  filterStatus.textContent = `Showing ${visibleCount} of ${papers.length} publications.`;
}

paperFilters.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-filter]");
  if (button) filterPublications(button.dataset.filter);
});

// News links still reach their publication after a visitor has filtered the list.
for (const link of document.querySelectorAll('#news a[href^="#"]')) {
  link.addEventListener("click", () => {
    const paper = document.getElementById(link.hash.slice(1));
    if (paper?.hidden) filterPublications("all");
  });
}

paperFilters.hidden = false;
