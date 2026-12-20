(() => {
  'use strict';

  const menuButton = document.querySelector('.menu-toggle');
  const navigation = document.querySelector('.main-nav');
  if (menuButton && navigation) {
    menuButton.addEventListener('click', () => {
      const expanded = menuButton.getAttribute('aria-expanded') === 'true';
      menuButton.setAttribute('aria-expanded', String(!expanded));
      navigation.classList.toggle('is-open', !expanded);
    });
    navigation.querySelectorAll('a').forEach((link) => link.addEventListener('click', () => {
      menuButton.setAttribute('aria-expanded', 'false');
      navigation.classList.remove('is-open');
    }));
  }

  const healthDot = document.getElementById('nav-health-dot');
  if (healthDot) {
    fetch('/health', { headers: { Accept: 'application/json' } })
      .then((response) => { healthDot.classList.toggle('health-offline', !response.ok); healthDot.title = response.ok ? 'Prediction service is healthy' : 'Prediction service is unavailable'; })
      .catch(() => { healthDot.classList.add('health-offline'); healthDot.title = 'Health status unavailable'; });
  }

  const benchmarkGrid = document.getElementById('benchmark-grid');
  const benchmarkStatus = document.getElementById('benchmark-status');
  const money = (value) => {
    const amount = Number(value);
    if (!Number.isFinite(amount)) return '—';
    if (amount >= 1e9) return `$${(amount / 1e9).toFixed(2)}B`;
    if (amount >= 1e6) return `$${(amount / 1e6).toFixed(1)}M`;
    return `$${amount.toLocaleString('en-US', { maximumFractionDigits: 0 })}`;
  };
  const escapeHTML = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);

  function renderBenchmark(movie) {
    const slug = encodeURIComponent(movie.slug || '');
    const title = escapeHTML(movie.title || 'Untitled film');
    const year = escapeHTML(movie.release_year || '');
    const posterPath = `/static/images/posters/${slug}.jpg`;
    const predicted = movie.predicted_revenue_formatted || money(movie.predicted_revenue);
    const actual = movie.actual_revenue_formatted || money(movie.actual_revenue);
    return `<article class="benchmark-card">
      <div class="benchmark-poster"><div class="poster-fallback" aria-hidden="true">C<span>·</span>P</div><img src="${posterPath}" alt="${title} poster" loading="lazy" onload="this.parentElement.classList.add('has-image')" onerror="this.remove()"><span class="benchmark-year">${year}</span></div>
      <h3>${title}</h3><p class="benchmark-meta">Model estimate vs. recorded box office</p>
      <div class="benchmark-stats"><div class="benchmark-stat"><span>Predicted gross</span><strong>${escapeHTML(predicted)}</strong></div><div class="benchmark-stat actual"><span>Actual gross</span><strong>${escapeHTML(actual)}</strong></div></div>
    </article>`;
  }

  if (benchmarkGrid) {
    fetch('/movies', { headers: { Accept: 'application/json' } })
      .then((response) => { if (!response.ok) throw new Error('Benchmark endpoint returned an error.'); return response.json(); })
      .then((payload) => {
        const allowedSlugs = new Set(['wicked', 'dune-part-two', 'alien-romulus', 'the-substance']);
        const movies = (Array.isArray(payload.movies) ? payload.movies : []).filter((movie) => allowedSlugs.has(movie.slug));
        if (!movies.length) throw new Error('The selected benchmark movies are currently unavailable.');
        benchmarkGrid.innerHTML = movies.map(renderBenchmark).join('');
        if (benchmarkStatus) benchmarkStatus.textContent = `${movies.length} FILMS`; 
      })
      .catch(() => {
        benchmarkGrid.innerHTML = '<p class="benchmark-loading benchmark-error">Benchmark examples could not be loaded right now. You can still use the prediction form below.</p>';
        if (benchmarkStatus) benchmarkStatus.textContent = 'DATA TEMPORARILY UNAVAILABLE';
      });
  }

  const form = document.getElementById('prediction-form');
  const franchiseCheckbox = document.getElementById('is_franchise');
  const priorRevenue = document.getElementById('prior_franchise_revenue');
  const revenueWrap = document.getElementById('franchise-revenue-wrap');
  const submitLabel = document.getElementById('submit-label');

  function syncFranchiseField() {
    if (!franchiseCheckbox || !priorRevenue || !revenueWrap) return;
    const enabled = franchiseCheckbox.checked;
    priorRevenue.disabled = !enabled;
    revenueWrap.classList.toggle('is-visible', enabled);
    if (!enabled) priorRevenue.value = '';
  }
  if (franchiseCheckbox) {
    franchiseCheckbox.addEventListener('change', syncFranchiseField);
    syncFranchiseField();
  }

  if (form) {
    form.addEventListener('reset', () => window.setTimeout(syncFranchiseField, 0));
    form.addEventListener('submit', () => {
      if (submitLabel) submitLabel.textContent = 'Generating prediction…';
      const submitButton = document.getElementById('submit-btn');
      if (submitButton) submitButton.setAttribute('aria-busy', 'true');
    });
  }
})();
