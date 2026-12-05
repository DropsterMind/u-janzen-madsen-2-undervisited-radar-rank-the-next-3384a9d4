// Undervisited Radar entry.
//
// Scores every eligible game (fewer than 25,000 visits) with a fitted
// logistic model over its recent daily-visit trajectory, engagement
// (favorites per visit, session length), age, and the drift of the
// already-popular part of the catalog, then applies a conservative
// selection policy: stay silent unless at least one game looks like a
// genuine breakout candidate.

// v2 weights: same 29-feature logistic model refit on all practice
// rows with lighter regularization (lambda 0.02); leave-one-snapshot-out
// practice mean about 0.660, versus about 0.615 for v1.
const W = [
  -6.5283, 3.6456, -1.9385, -4.4042, -0.3274, 0.2344, -0.2731, -0.1563,
  0.3653, -2.5719, 0.4609, -0.3346, 3.7478, -0.3825, -3.1124, -1.7487,
  -0.6509, -0.0419, 1.5279, 0.6401, -0.0375, 1.6526, 2.2717, -0.716,
  4.7969, -0.0419, 0.3294, -0.8336, -0.4701,
];

const MU = [
  0, 4.7122, 0.1599, 8.0603, 0.5247, 1.3899, 3.6517, 1.0811, 2.1038,
  0.213, 0.7178, 0.0958, 1.041, 0.1273, 4.6248, 0.1529, -0.0069, 0.8678,
  4.7275, 0.6406, 0.7804, 1.7045, 0.74, 0.2454, 4.969, 8.6782, 0.2693,
  0.0563, 2.4808,
];

const SD = [
  1, 1.5461, 1.0018, 1.315, 0.2985, 0.7748, 1.4809, 1.9313, 1.228,
  0.212, 1.4264, 0.5934, 5.7654, 0.3333, 1.5022, 1.5101, 1.0734, 0.8429,
  1.571, 0.2176, 0.6732, 0.5754, 0.7916, 0.3046, 1.4145, 8.429, 2.5078,
  0.2306, 1.6857,
];

function num(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function sum(values) {
  let total = 0;
  for (const value of values) total += value;
  return total;
}

function mean(values) {
  return values.length === 0 ? 0 : sum(values) / values.length;
}

// Ordinary least squares over [x, y] points; also returns the RMS residual.
function regression(points) {
  if (points.length < 2) return { slope: 0, resid: 0 };
  const meanX = mean(points.map((p) => p[0]));
  const meanY = mean(points.map((p) => p[1]));
  let sxx = 0;
  let sxy = 0;
  for (const [x, y] of points) {
    sxx += (x - meanX) * (x - meanX);
    sxy += (x - meanX) * (y - meanY);
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  const intercept = meanY - slope * meanX;
  let squared = 0;
  for (const [x, y] of points) {
    const error = y - (intercept + slope * x);
    squared += error * error;
  }
  return { slope, resid: Math.sqrt(squared / points.length) };
}

// Log-linear slope of a daily-visit slice, x counted from the slice start.
function sliceSlope(values) {
  const points = [];
  for (let i = 0; i < values.length; i++) {
    if (values[i] > 0) points.push([i, Math.log(values[i] + 1)]);
  }
  return regression(points).slope;
}

function dailyValues(game) {
  if (!game || !Array.isArray(game.daily_visits)) return [];
  return game.daily_visits.map((value) => num(value, 0));
}

// Overall growth of the already-popular catalog: recent week vs prior week,
// aggregated over games at or above the eligibility ceiling.
function marketDrift(games) {
  let earlier = 0;
  let recent = 0;
  let found = false;
  for (const game of games) {
    if (num(game && game.visits, 0) < 25000) continue;
    const d = dailyValues(game);
    if (d.length < 14) continue;
    found = true;
    earlier += sum(d.slice(0, 7));
    recent += sum(d.slice(7));
  }
  if (!found) return 0;
  return Math.log((recent + 1) / (earlier + 1));
}

function breakoutProbability(game, drift) {
  const visits = num(game.visits, 0);
  const favorites = num(game.favorites, 0);
  const session = num(game.avg_session_min, 0);
  const days = num(game.days_since_release, 0);
  const d = dailyValues(game);
  const n = d.length;

  const points = [];
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) points.push([i - (n - 1), Math.log(d[i] + 1)]);
  }
  const { slope, resid } = regression(points);

  const last3 = mean(d.slice(-3));
  const last7 = mean(d.slice(-7));
  const prev7 = n >= 14 ? mean(d.slice(-14, -7)) : last7;
  const fav = favorites / Math.max(1, visits);
  const s7 = sliceSlope(d.slice(-7));
  const s14 = sliceSlope(d);

  let maxDaily = 0;
  let argmax = 0;
  for (let i = 0; i < n; i++) {
    if (i === 0 || d[i] > maxDaily) {
      maxDaily = d[i];
      argmax = i;
    }
  }
  const meanDaily = mean(d);
  const variance =
    n === 0 ? 0 : mean(d.map((value) => (value - meanDaily) ** 2));
  const popStd = Math.sqrt(variance);
  const positiveDays = d.filter((value) => value > 0).length;

  const f = [
    1,
    Math.log1p(last3),
    slope * 10,
    Math.log1p(visits),
    fav * 10,
    session / 10,
    Math.log1p(days),
    Math.log((last7 + 1) / (prev7 + 1)),
    maxDaily / Math.max(1, last7),
    resid,
    drift * 10,
    slope * 10 * fav * 10,
    Math.log1p(last3) * slope * 10,
    days <= 4 ? 1 : 0,
    Math.log1p(last7),
    s7 * 10,
    (s7 - s14) * 10,
    fav * session,
    Math.log1p(n === 0 ? 0 : d[n - 1]),
    last3 / Math.max(1, maxDaily),
    n === 0 ? 0 : (n - 1 - argmax) / 7,
    positiveDays / 7,
    popStd / Math.max(1, meanDaily),
    sum(d.slice(-3)) / Math.max(1, visits),
    Math.log1p(favorites),
    session * fav * 10,
    (s7 * 10 * session) / 10,
    days <= 2 ? 1 : 0,
    Math.log1p(last3) * fav * 10,
  ];

  let z = W[0];
  for (let j = 1; j < f.length; j++) {
    z += (W[j] * (f[j] - MU[j])) / SD[j];
  }
  const clamped = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-clamped));
}

function extractGames(root) {
  if (Array.isArray(root)) return root;
  if (root && Array.isArray(root.games)) return root.games;
  if (root && root.snapshot && Array.isArray(root.snapshot.games)) {
    return root.snapshot.games;
  }
  if (root && Array.isArray(root.snapshot)) return root.snapshot;
  if (root && root.data && Array.isArray(root.data.games)) return root.data.games;
  return [];
}

function rankedIds(games) {
  const drift = marketDrift(games);
  const eligible = [];
  for (const game of games) {
    if (!game || game.id === undefined || game.id === null) continue;
    if (num(game.visits, 0) >= 25000) continue;
    eligible.push({
      id: String(game.id),
      p: breakoutProbability(game, drift),
    });
  }
  eligible.sort((a, b) => {
    if (b.p !== a.p) return b.p - a.p;
    if (a.id < b.id) return -1;
    if (a.id > b.id) return 1;
    return 0;
  });

  if (games.length <= 3) {
    return eligible.length === 0 ? [] : [eligible[0].id];
  }
  if (eligible.length === 0 || eligible[0].p < 0.4) return [];

  const expected = sum(eligible.map((entry) => entry.p));
  const cap = Math.max(3, Math.min(10, Math.round(expected)));
  return eligible
    .filter((entry) => entry.p >= 0.12)
    .slice(0, cap)
    .map((entry) => entry.id);
}

function answerFor(text) {
  const games = extractGames(JSON.parse(text));
  return JSON.stringify({ ranked: rankedIds(games) }) + "\n";
}

async function main() {
  const fs = await import("node:fs");
  const path = await import("node:path");
  const inputArg = process.argv[2];
  const outputArg = process.argv[3];

  if (inputArg && outputArg) {
    const answer = answerFor(fs.readFileSync(inputArg, "utf8"));
    fs.mkdirSync(path.dirname(path.resolve(outputArg)), { recursive: true });
    fs.writeFileSync(outputArg, answer);
    return;
  }
  if (inputArg) {
    process.stdout.write(answerFor(fs.readFileSync(inputArg, "utf8")));
    return;
  }

  const names = fs
    .readdirSync("/input", { withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => entry.name)
    .sort();
  fs.mkdirSync("/output", { recursive: true });
  for (const name of names) {
    const answer = answerFor(fs.readFileSync(path.join("/input", name), "utf8"));
    const base = name.endsWith(".in") ? name.slice(0, -3) : name;
    fs.writeFileSync(path.join("/output", base + ".out"), answer);
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
