// Configuration de l'API avec Hugging Face spaces
const API_URL = "https://aya-ya-youtube-sentiment-classifier-api.hf.space";

// Éléments DOM
const analyzeBtn = document.getElementById("analyzeBtn");
const toggleThemeBtn = document.getElementById("toggleTheme");
const loading = document.getElementById("loading");
const results = document.getElementById("results");
const errorDiv = document.getElementById("error");
const commentsList = document.getElementById("commentsList");
const copyBtn = document.getElementById("copyBtn");

// État
let allPredictions = [];
let currentFilter = "all";

// Dark mode
toggleThemeBtn.addEventListener("click", () => {
  document.body.classList.toggle("dark");
  toggleThemeBtn.textContent = document.body.classList.contains("dark")
    ? "☀️"
    : "🌙";
});

// Analyser les commentaires
analyzeBtn.addEventListener("click", async () => {
  try {
    showLoading();
    hideError();

    // Récupérer les commentaires depuis la page YouTube
    const [tab] = await chrome.tabs.query({
      active: true,
      currentWindow: true,
    });

    if (!tab.url.includes("youtube.com/watch")) {
      throw new Error("Veuillez ouvrir une vidéo YouTube");
    }

    // Injecter le script pour extraire les commentaires
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      function: extractComments,
    });

    const comments = results[0].result;

    if (!comments || comments.length === 0) {
      throw new Error(
        "Aucun commentaire trouvé. Scrollez la page pour charger les commentaires."
      );
    }

    console.log(`${comments.length} commentaires extraits`);

    // Envoyer à l'API
    const response = await fetch(`${API_URL}/predict_batch`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ comments }),
    });

    if (!response.ok) {
      throw new Error(`Erreur API: ${response.status}`);
    }

    const data = await response.json();

    allPredictions = data.predictions;
    displayResults(data);
  } catch (error) {
    showError(error.message);
    console.error("Erreur:", error);
  } finally {
    hideLoading();
  }
});

// Fonction d'extraction des commentaires (s'exécute dans la page YouTube)
function extractComments() {
  // Essayer plusieurs sélecteurs (YouTube change souvent)
  let commentElements = document.querySelectorAll(
    "ytd-comment-renderer #content-text"
  );

  // Si rien trouvé, essayer un autre sélecteur
  if (commentElements.length === 0) {
    commentElements = document.querySelectorAll("#content-text");
  }

  // Encore un autre
  if (commentElements.length === 0) {
    commentElements = document.querySelectorAll(
      "yt-formatted-string#content-text"
    );
  }

  // Dernier essai
  if (commentElements.length === 0) {
    commentElements = document.querySelectorAll(
      "#comment-content #content-text"
    );
  }

  const comments = [];

  commentElements.forEach((el) => {
    const text = el.textContent.trim();
    if (text && text.length > 5) {
      comments.push(text);
    }
  });

  console.log(`Commentaires extraits: ${comments.length}`);
  return comments.slice(0, 100);
}

// Afficher les résultats
function displayResults(data) {
  // Statistiques
  document.getElementById("positiveCount").textContent =
    data.statistics.positive;
  document.getElementById(
    "positivePercent"
  ).textContent = `${data.statistics.positive_percent}%`;

  document.getElementById("neutralCount").textContent = data.statistics.neutral;
  document.getElementById(
    "neutralPercent"
  ).textContent = `${data.statistics.neutral_percent}%`;

  document.getElementById("negativeCount").textContent =
    data.statistics.negative;
  document.getElementById(
    "negativePercent"
  ).textContent = `${data.statistics.negative_percent}%`;

  // Liste des commentaires
  renderComments(allPredictions);

  results.classList.remove("hidden");
}

// Rendre les commentaires
function renderComments(predictions) {
  const filtered =
    currentFilter === "all"
      ? predictions
      : predictions.filter((p) => p.sentiment === parseInt(currentFilter));

  commentsList.innerHTML = "";

  filtered.forEach((pred) => {
    const item = document.createElement("div");
    item.className = "comment-item";

    const sentimentClass =
      pred.sentiment === 1
        ? "positive"
        : pred.sentiment === 0
        ? "neutral"
        : "negative";

    item.innerHTML = `
      <div class="comment-header">
        <span class="sentiment-badge sentiment-${sentimentClass}">
          ${pred.sentiment_label}
        </span>
        <span class="confidence">${(pred.confidence * 100).toFixed(1)}%</span>
      </div>
      <div class="comment-text">${pred.text}</div>
    `;

    commentsList.appendChild(item);
  });

  if (filtered.length === 0) {
    commentsList.innerHTML =
      '<p style="text-align:center;color:#666;">Aucun commentaire dans cette catégorie</p>';
  }
}

// Filtres
document.querySelectorAll(".filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document
      .querySelectorAll(".filter-btn")
      .forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentFilter = btn.dataset.filter;
    renderComments(allPredictions);
  });
});

// Copier les résultats
copyBtn.addEventListener("click", () => {
  const stats = `Statistiques des commentaires YouTube:
Positifs: ${document.getElementById("positiveCount").textContent} (${
    document.getElementById("positivePercent").textContent
  })
Neutres: ${document.getElementById("neutralCount").textContent} (${
    document.getElementById("neutralPercent").textContent
  })
Négatifs: ${document.getElementById("negativeCount").textContent} (${
    document.getElementById("negativePercent").textContent
  })

Détails:
${allPredictions.map((p) => `${p.sentiment_label}: ${p.text}`).join("\n")}
`;

  navigator.clipboard.writeText(stats).then(() => {
    copyBtn.textContent = "✓ Copié !";
    setTimeout(() => {
      copyBtn.textContent = "📋 Copier les résultats";
    }, 2000);
  });
});

// Fonctions utilitaires
function showLoading() {
  loading.classList.remove("hidden");
  results.classList.add("hidden");
  analyzeBtn.disabled = true;
}

function hideLoading() {
  loading.classList.add("hidden");
  analyzeBtn.disabled = false;
}

function showError(message) {
  errorDiv.textContent = `❌ ${message}`;
  errorDiv.classList.remove("hidden");
}

function hideError() {
  errorDiv.classList.add("hidden");
}
