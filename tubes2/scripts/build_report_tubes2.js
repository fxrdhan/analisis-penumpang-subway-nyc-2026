// Builds the formal academic report of Tugas Besar UAS Data Sains dan Analisis
// (Predictive modeling of NYC Subway Hourly Ridership, 2026) matching the exact
// Telkom University formatting & typography of the Tubes 1 UTS report.
// Usage: NODE_PATH=/Users/macbook/Documents/DSA-MTA/build/report/node_modules node build_report_tubes2.js <meta.json> <results.json> <fig_dir> <out.docx> <aux_dir> [toc_pages.json]
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, HeadingLevel, WidthType, BorderStyle, ShadingType, LevelFormat, Footer, PageNumber,
  NumberFormat, TabStopType, LeaderType, Tab, SectionType, VerticalAlign, Bookmark, InternalHyperlink, ExternalHyperlink, UnderlineType,
} = require("docx");
const { Math: DocxMath, latexToMath } = require("docx/math");

const META = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const R = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const FIGS = process.argv[4];
const OUT = process.argv[5];
const AUX_DIR = process.argv[6];
const TOC_PAGES = process.argv[7] && fs.existsSync(process.argv[7])
  ? JSON.parse(fs.readFileSync(process.argv[7], "utf8"))
  : {};

const LOGO = "/Users/macbook/Documents/DSA-MTA/build/report/assets/logo_telkom.png";
const COLAB_URL = "https://colab.research.google.com/github/fxrdhan/analisis-penumpang-subway-nyc-2026/blob/main/tubes2/Pemodelan_Penumpang_Subway_NYC_2026.ipynb";
const FONT = "Times New Roman";
const MONO = "Courier New";
const GRAY = "8C8C8C";

const CM = 567;
const PAGE = { width: 11906, height: 16838 };
const MARGIN = { top: 3 * CM, right: 3 * CM, bottom: 3 * CM, left: 4 * CM, header: 708, footer: 708 };
const CONTENT_W = PAGE.width - MARGIN.left - MARGIN.right;
const LINE = 360;

// Indonesian number formatting: 3.465.858 and 0,3175
const n = (x, d = 0) => Number(x).toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 2) => `${n(x, d)}%`;
const mil = (x, d = 2) => `${n(x / 1e6, d)} juta`;
const MONTHS = "Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember".split(" ");
const dateId = (iso) => {
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return `${d} ${MONTHS[m - 1]} ${y}`;
};

function fit(widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const out = widths.map((w) => Math.round((w * CONTENT_W) / total));
  out[out.length - 1] += CONTENT_W - out.reduce((a, b) => a + b, 0);
  return out;
}

function runs(text, base = {}) {
  return String(text).split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|§[^§]+§|https?:\/\/[^\s)]+|doi:\s*10\.\d{4,9}\/[^\s,]+[^\s.,)])/).filter(Boolean).flatMap((part) => {
    if (part.startsWith("§") && part.endsWith("§")) {
      return [new DocxMath({ children: latexToMath(part.slice(1, -1)) })];
    }
    if (/^https?:\/\//.test(part)) {
      const m = part.match(/^(.*?)([.,;:]?)$/);
      const url = m[1], trail = m[2];
      const link = new ExternalHyperlink({
        link: url,
        children: [new TextRun({ ...base, text: url, color: "000000", underline: { type: UnderlineType.NONE } })],
      });
      return trail ? [link, new TextRun({ ...base, text: trail })] : [link];
    }
    if (/^doi:\s*10\./.test(part)) {
      const doi = part.replace(/^doi:\s*/, "");
      return [
        new TextRun({ ...base, text: "doi: " }),
        new ExternalHyperlink({
          link: `https://doi.org/${doi}`,
          children: [new TextRun({ ...base, text: doi, color: "000000", underline: { type: UnderlineType.NONE } })],
        }),
      ];
    }
    if (part.startsWith("**")) return [new TextRun({ ...base, text: part.slice(2, -2), bold: true })];
    if (part.startsWith("`")) {
      const size = base.size ? base.size - 2 : 22;
      const code = part.slice(1, -1);
      const t = !base.size && code.length <= 24 ? code.replace(/ /g, "\u00A0") : code;
      return [new TextRun({ ...base, text: t, font: MONO, size })];
    }
    if (part.startsWith("*") && part.length > 2) return [new TextRun({ ...base, text: part.slice(1, -1), italics: true })];
    return [new TextRun({ ...base, text: part })];
  });
}
const plain = (text) => String(text).replace(/§[^§]+§/g, "").replace(/[*`]/g, "");

const body = (text) => new Paragraph({
  children: runs(text), alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: 720 }, spacing: { after: 120, line: LINE },
});
let numberedList = 0;
const numbered = (items) => {
  numberedList += 1;
  return items.map((text) => new Paragraph({
    numbering: { reference: "numbers", level: 0, instance: numberedList }, children: runs(text),
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: LINE },
  }));
};

const toc = [];
let chapter = 0;
let tableNo = 0;
let figureNo = 0;
let eqNo = 0;
function anchor(entry) {
  entry.anchor = `_Toc${String(toc.length + 1).padStart(3, "0")}`;
  toc.push(entry);
  return entry.anchor;
}
function bab(roman, title, { first = false } = {}) {
  chapter += 1; tableNo = 0; figureNo = 0; eqNo = 0;
  const id = anchor({ level: 0, text: `BAB ${roman} ${title}`, search: title });
  return new Paragraph({
    heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER, pageBreakBefore: !first,
    children: [new Bookmark({ id, children: [new TextRun({ text: `BAB ${roman}` }), new TextRun({ text: title, break: 1 })] })],
  });
}
function eq(latex) {
  eqNo += 1;
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    tabStops: [
      { type: TabStopType.CENTER, position: Math.round(CONTENT_W / 2) },
      { type: TabStopType.RIGHT, position: CONTENT_W },
    ],
    spacing: { before: 50, after: 90, line: 260 },
    children: [
      new TextRun({ children: [new Tab()] }),
      new DocxMath({ children: latexToMath(latex) }),
      new TextRun({ children: [new Tab(), `(${chapter}.${eqNo})`] }),
    ],
  });
}
const eqref = (k = 1) => `Persamaan (${chapter}.${eqNo + k})`;
function sub(num, title) {
  const text = `${num} ${title}`;
  const id = anchor({ level: 1, text, search: plain(text) });
  return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new Bookmark({ id, children: runs(text) })] });
}
function sub3(num, title) {
  const text = `${num} ${title}`;
  const id = anchor({ level: 2, text, search: plain(text) });
  return new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new Bookmark({ id, children: runs(text) })] });
}
function unnumbered(title) {
  const id = anchor({ level: 0, text: title, search: title });
  return new Paragraph({
    heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER, pageBreakBefore: true,
    children: [new Bookmark({ id, children: [new TextRun({ text: title })] })],
  });
}

const line = { style: BorderStyle.SINGLE, size: 4, color: GRAY };
const cellBorders = { top: line, bottom: line, left: line, right: line };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: none, bottom: none, left: none, right: none };

function cell(text, width, { header = false, keepNext = false, align, fontSize = 18, padY = 45 } = {}) {
  const parts = String(text).split("\n");
  return new TableCell({
    width: { size: width, type: WidthType.DXA }, borders: cellBorders,
    shading: header ? { type: ShadingType.CLEAR, color: "auto", fill: "E7E6E6" } : undefined,
    margins: { top: padY, bottom: padY, left: 75, right: 75 },
    verticalAlign: VerticalAlign.CENTER,
    children: parts.map((part, idx) => new Paragraph({
      alignment: header ? AlignmentType.CENTER : (align || AlignmentType.LEFT),
      spacing: { line: 230, after: idx < parts.length - 1 ? 40 : 0 }, keepNext,
      children: runs(part, { size: fontSize, bold: header || undefined }),
    })),
  });
}

function caption(kind, no, text, size) {
  return [new TextRun({ text: `${kind} ${chapter}.${no} `, bold: true, size }), ...runs(text, { size })];
}

const tableChecks = [];
function table(title, rawWidths, header, rows, { numeric = [], fontSize = 18, compact = false } = {}) {
  tableNo += 1;
  const widths = fit(rawWidths);
  const padY = compact ? 30 : 45;
  const trs = [new TableRow({
    tableHeader: true, cantSplit: true,
    children: header.map((h, i) => cell(h, widths[i], { header: true, keepNext: true, fontSize, padY })),
  })];
  rows.forEach((row, r) => {
    const keepNext = r < rows.length - 1;
    trs.push(new TableRow({
      cantSplit: true,
      children: row.map((c, i) => cell(c, widths[i], {
        keepNext, fontSize, padY, align: numeric.includes(i) ? AlignmentType.RIGHT : undefined,
      })),
    }));
  });
  tableChecks.push({ caption: plain(`Tabel ${chapter}.${tableNo} ${title}`), last: rows[rows.length - 1].map(plain) });
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: compact ? 120 : 180, after: 80 },
      children: caption("Tabel", tableNo, title, 22),
    }),
    new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths, rows: trs }),
    new Paragraph({ spacing: { after: compact ? 60 : 120 }, children: [] }),
  ];
}
const tref = (k = 1) => `Tabel ${chapter}.${tableNo + k}`;
const fref = (k = 1) => `Gambar ${chapter}.${figureNo + k}`;

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function figure(filename, title, alt, { widthIn = 5.5, maxHeightIn = 7.5, before = 140 } = {}) {
  figureNo += 1;
  const full = path.join(FIGS, filename);
  const { w, h } = pngSize(full);
  const wIn = Math.min(widthIn, (maxHeightIn * w) / h);
  const width = Math.round(wIn * 96);
  const height = Math.round((width * h) / w);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before, after: 60 },
      children: [new ImageRun({
        type: "png", data: fs.readFileSync(full), transformation: { width, height },
        altText: { title: `Gambar ${chapter}.${figureNo}`, description: alt, name: filename },
      })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 180 },
      children: caption("Gambar", figureNo, title, 22),
    }),
  ];
}

const colabLink = () => [
  new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [new ExternalHyperlink({
      link: COLAB_URL,
      children: [new TextRun({ text: COLAB_URL, font: FONT, size: 20, color: "000000", underline: { type: UnderlineType.NONE } })],
    })],
  }),
];

// ---------- Verified dynamic metrics from JSON ----------
const S = R.split;
const B_MED = R.baselines.station_hour_median;
const B_NAIVE = R.baselines.seasonal_naive_168h;
const SA = R.scenarios.A;
const SB = R.scenarios.B;
const AB_TT = R.ablations.target_transform_lgbm_A;
const AB_HOL = R.ablations.holiday_feature_lgbm_A;
const AB_OOV = R.ablations.oov_month_embedding_diagnostic;
const EA = R.error_analysis;
const SHAP_A = R.shap_lgbm_A_mean_abs;
const SHAP_B = R.shap_lgbm_B_mean_abs;

// IEEE References (numbered automatically in order of first citation)
const ACCESSED = "23 Desember 2026";
const SOURCES = {
  dataset: `Metropolitan Transportation Authority, “MTA Subway Hourly Ridership: Beginning 2025,” *data.ny.gov*. Diakses: ${ACCESSED}. [Daring]. Tersedia: https://data.ny.gov/d/5wq4-mkjj`,
  overview: `Metropolitan Transportation Authority, “MTA Subway Hourly Ridership Overview,” *data.ny.gov*. Diakses: ${ACCESSED}. [Daring]. Tersedia: https://data.ny.gov/api/views/5wq4-mkjj/files/fecde4fe-54f3-4233-9b4f-b9ff58d0402e?download=true&filename=MTA_SubwayHourlyRidership_Overview.pdf`,
  dictionary: `Metropolitan Transportation Authority, “MTA Subway Hourly Ridership Data Dictionary,” *data.ny.gov*. Diakses: ${ACCESSED}. [Daring]. Tersedia: https://data.ny.gov/api/views/5wq4-mkjj/files/3ad6ff48-c4f5-474c-8c5d-2a51173bd554?download=true&filename=MTA_SubwayHourlyRidership_DataDictionary.pdf`,
  soql: `Tyler Technologies, “SoQL Function and Keyword Listing,” *Socrata Developer Portal*. Diakses: ${ACCESSED}. [Daring]. Tersedia: https://dev.socrata.com/docs/functions/`,
  headers: `Tyler Technologies, “Response Codes & Headers,” *Socrata Developer Portal*. Diakses: ${ACCESSED}. [Daring]. Tersedia: https://dev.socrata.com/docs/response-codes`,
  opm: `U.S. Office of Personnel Management, “Federal Holidays,” *OPM.gov*. Diakses: ${ACCESSED}. [Daring]. Tersedia: https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/`,
  hyndman: `R. J. Hyndman dan G. Athanasopoulos, *Forecasting: Principles and Practice*, ed. ke-3. Melbourne, Australia: OTexts, 2021. [Daring]. Tersedia: https://otexts.com/fpp3/`,
  ridge: `A. E. Hoerl dan R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” *Technometrics*, vol. 12, no. 1, hlm. 55—67, Feb. 1970, doi: 10.1080/00401706.1970.10488634.`,
  sklearn: `F. Pedregosa dkk., “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, vol. 12, hlm. 2825—2830, Okt. 2011.`,
  lgbm: `G. Ke dkk., “LightGBM: A Highly Efficient Gradient Boosting Decision Tree,” dalam *Advances in Neural Information Processing Systems*, vol. 30, Long Beach, CA, USA, Des. 2017, hlm. 3149—3157.`,
  xgb: `T. Chen dan C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” dalam *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, San Francisco, CA, USA, Agu. 2016, hlm. 785—794, doi: 10.1145/2939672.2939785.`,
  emb: `C. Guo dan F. Berkhahn, “Entity Embeddings of Categorical Variables,” Apr. 2016, arXiv:1604.06737, doi: 10.48550/arXiv.1604.06737.`,
  grinsztajn: `L. Grinsztajn, E. Oyallon, dan G. Varoquaux, “Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?” dalam *Advances in Neural Information Processing Systems*, vol. 35, New Orleans, LA, USA, Nov.—Des. 2022, hlm. 507—520.`,
  treeshap: `S. M. Lundberg dkk., “From Local Explanations to Global Understanding with Explainable AI for Trees,” *Nature Machine Intelligence*, vol. 2, no. 1, hlm. 56—67, Jan. 2020, doi: 10.1038/s42256-019-0138-9.`,
};
const cited = [];
const cite = (...keys) => keys.map((k) => {
  if (!SOURCES[k]) throw new Error(`unknown source: ${k}`);
  if (!cited.includes(k)) cited.push(k);
  return `[${cited.indexOf(k) + 1}]`;
}).join(", ");

// ---------- Cover ----------
const center = (text, { size = 24, bold = false, after = 0, before = 0 } = {}) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before, after, line: 276 }, children: runs(text, { size, bold }),
});
function coverMembers() {
  const widths = [3800, 2000];
  const row = (name, nim) => new TableRow({
    children: [name, nim].map((t, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA }, borders: noBorders, verticalAlign: VerticalAlign.CENTER,
      margins: { top: 20, bottom: 20, left: 80, right: 80 },
      children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT, children: runs(t) })],
    })),
  });
  return new Table({
    alignment: AlignmentType.CENTER, width: { size: widths[0] + widths[1], type: WidthType.DXA },
    columnWidths: widths, borders: noBorders,
    rows: [
      row("Muhammad Raffi Ibrahim", "101032300020"),
      row("Zacky Yusup Hakim", "101032300183"),
      row("Firdaus Arif Ramadhani", "101032300131"),
    ],
  });
}
const logo = pngSize(LOGO);
const LOGO_W = Math.round(5 / 2.54 * 96);
const cover = [
  center("LAPORAN TUGAS BESAR UAS", { size: 28, bold: true, after: 60 }),
  center("MATA KULIAH DATA SAINS DAN ANALISIS", { size: 24, bold: true, after: 360 }),
  center("PEMODELAN PREDIKTIF PENUMPANG *SUBWAY*", { size: 32, bold: true, after: 60 }),
  center("NEW YORK CITY PER JAM", { size: 32, bold: true, after: 60 }),
  center("TAHUN 2026", { size: 32, bold: true, after: 180 }),
  center("Rekayasa Fitur, Perbandingan Model Lintas Keluarga, Uji Ablasi, dan Analisis Galat", { size: 23, after: 520 }),
  new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 520 },
    children: [new ImageRun({
      type: "png", data: fs.readFileSync(LOGO),
      transformation: { width: LOGO_W, height: Math.round((LOGO_W * logo.h) / logo.w) },
      altText: { title: "Logo Universitas Telkom", description: "Logo vertikal Universitas Telkom", name: "logo_telkom.png" },
    })],
  }),
  center("Disusun oleh:", { after: 120 }),
  coverMembers(),
  center("", { after: 1150 }),
  center("PROGRAM STUDI S1 TEKNIK KOMPUTER", { size: 26, bold: true }),
  center("FAKULTAS TEKNIK ELEKTRO", { size: 26, bold: true }),
  center("UNIVERSITAS TELKOM", { size: 26, bold: true }),
  center("2026", { size: 26, bold: true }),
];

// Event annotations for worst 8 test days
const DAY_NOTES = {
  "2026-11-26": "Thanksgiving Day (libur penutupan penuh)",
  "2026-11-01": "Minggu NYC Marathon dan peralihan DST",
  "2026-11-27": "Black Friday (hari jembatan non-libur federal)",
  "2026-11-25": "Rabu menjelang Thanksgiving (arus mudik)",
  "2026-12-05": "Sabtu awal Desember (lonjakan belanja akhir pekan)",
  "2026-11-28": "Sabtu libur panjang pasca-Thanksgiving",
  "2026-11-11": "Veterans Day (libur federal parsial, swasta masuk)",
  "2026-11-07": "Sabtu awal November (aktivitas akhir pekan tinggi)",
};

const rmsleDropNaivePct = ((B_NAIVE.test.rmsle - SB.XGBoost.test.rmsle) / B_NAIVE.test.rmsle) * 100;
const ridgeDropPct = ((SA.Ridge.test.rmsle - SB.Ridge.test.rmsle) / SA.Ridge.test.rmsle) * 100;
const logDropPct = ((AB_TT.train_on_raw_ridership.rmsle - AB_TT.train_on_log_ridership.rmsle) / AB_TT.train_on_raw_ridership.rmsle) * 100;
const holDropPct = ((AB_HOL.holidays_only_without_feature.rmsle - AB_HOL.holidays_only_with_feature.rmsle) / AB_HOL.holidays_only_without_feature.rmsle) * 100;
const wapeHolDiff = AB_HOL.holidays_only_without_feature.wape_pct - AB_HOL.holidays_only_with_feature.wape_pct;

// ---------- Main Content ----------
const content = [
  bab("I", "PENDAHULUAN", { first: true }),
  sub("1.1", "Latar Belakang"),
  body(`Tugas Besar Ujian Tengah Semester (UTS) sebelumnya telah mengumpulkan, memvalidasi, membersihkan, dan menelaah *dataset* penumpang kereta bawah tanah *New York City* (NYC) yang diterbitkan oleh *Metropolitan Transportation Authority* (MTA), yakni *MTA Subway Hourly Ridership* tahun 2026, dari portal data terbuka Negara Bagian New York ${cite("dataset")}. Empat temuan pokok dari penelaahan tersebut secara langsung menentukan rancangan tahap pemodelan pada laporan ini. Pertama, sebaran jumlah penumpang per jam-stasiun menceng kanan sangat tajam dengan nilai *skewness* ${n(META.skew_raw, 2)}, karena volumenya membentang dari satu penumpang pada dini hari hingga lebih dari 20.000 penumpang pada jam sibuk di stasiun pusat; transformasi \`log1p(ridership)\` diperlukan untuk menyeimbangkan skala tersebut hingga *skewness* turun menjadi ${n(META.skew_log, 2)}. Kedua, pola harian dan mingguan bersifat non-linear dengan dua puncak komuter pada hari kerja serta satu puncak landai pada akhir pekan. Ketiga, kolom \`transfers\` merupakan bagian langsung dari \`ridership\` ${cite("dictionary")} sehingga wajib dikeluarkan demi mencegah kebocoran target (*target leakage*). Keempat, sebagian besar hari kerja tersepi bertepatan dengan hari libur federal Amerika Serikat (AS) ${cite("opm")}, dan data berurutan sepanjang waktu sehingga pemisahan data harus mengikuti urutan kronologis.`),
  body("Laporan Tugas Besar Ujian Akhir Semester (UAS) ini merumuskan dan melaksanakan pemodelan prediktif jumlah penumpang per jam-stasiun sebagai kelanjutan langsung Tugas Besar UTS. Seluruh keputusan perancangan, mulai dari penguncian *snapshot* data, pembentukan dua skenario fitur kausal, pemilihan empat algoritma dari tiga keluarga model, pembandingan terhadap dua *baseline* tanpa pelatihan, hingga pembuktian keputusan desain lewat tiga eksperimen ablasi, diuji dan dipertanggungjawabkan secara kuantitatif. Seluruh pelatihan dan evaluasi dieksekusi pada Google Colab menggunakan akselerator *Graphics Processing Unit* (GPU) Tesla T4."),
  body("*Notebook* pemodelan beserta seluruh keluaran tabel dan grafik dapat diakses melalui tautan berikut."),
  ...colabLink(),

  sub("1.2", "Rumusan Masalah"),
  ...numbered([
    "Seberapa jauh model regresi non-linear, yakni *Light Gradient Boosting Machine* (`LightGBM`), *Extreme Gradient Boosting* (`XGBoost`), dan *PyTorch Entity-Embedding Multilayer Perceptron* (`PyTorch MLP`), melampaui model linear (`Ridge`) serta *baseline* tanpa pelatihan pada peramalan jumlah penumpang per jam-stasiun?",
    "Berapa besar peningkatan akurasi ketika fitur historis kausal (Skenario B) ditambahkan di atas fitur kalender dan lokasi murni (Skenario A)?",
    "Apakah keputusan desain utama, yaitu transformasi target `log1p`, indikator hari libur federal AS, dan penghindaran *embedding* diskrit pada variabel bulan, terbukti secara empiris memperbaiki generalisasi pada data uji masa depan?",
    "Pada segmen jam, kategori hari, *borough*, dan peristiwa kalender apa model terbaik tetap mencatat galat tertinggi, serta fitur apa yang paling dominan menurut nilai *Tree SHapley Additive exPlanations* (TreeSHAP)?",
  ]),

  sub("1.3", "Tujuan"),
  ...numbered([
    "Membangun *dataset* pemodelan jam-stasiun tahun 2026 yang terkunci versinya, terverifikasi 100% terhadap server MTA, dan tersimpan secara luring dalam format Parquet.",
    "Merancang dua skenario rekayasa fitur kausal bebas kebocoran data beserta pembagian kronologis *Train*, *Validation*, dan *Test* yang adil bagi seluruh model.",
    "Membandingkan kinerja, waktu latih, dan waktu inferensi empat model lintas tiga keluarga algoritma (`Ridge`, `LightGBM`, `XGBoost`, dan `PyTorch MLP`) terhadap dua *baseline* tanpa pelatihan.",
    "Membuktikan keputusan desain lewat eksperimen ablasi, menjelaskan kontribusi fitur melalui exact TreeSHAP, serta membedah sumber galat operasional sebagai dasar rekomendasi implementasi.",
  ]),

  sub("1.4", "Ruang Lingkup"),
  body(`Pemodelan memakai *snapshot* resmi MTA versi \`${META.version_last_modified}\` untuk rentang ${n(META.days)} hari penuh, mulai 1 Januari 2026 pukul 00.00 sampai ${dateId(META.end)} pukul 23.00. Pemilihan rilis 18 Desember 2026 sebagai kelanjutan versi 25 November pada UTS dilandasi dua alasan teknis. Pertama, berkas mentah versi 25 November tidak diarsipkan di *mirror* publik, sehingga penguncian versi terbaru ke berkas Parquet lokal berukuran ${n(META.parquet_size_mb, 2)} MB menjamin reproduksibilitas penuh. Kedua, rilis ini menyediakan periode uji tahanan masa depan selama 40 hari penuh pada 1 November—10 Desember 2026 yang memuat uji stres kalender nyata seperti *NYC Marathon*, *Veterans Day*, *Thanksgiving*, dan *Black Friday* tanpa memotong periode latih Januari—September.`),

  bab("II", "KAJIAN PUSTAKA"),
  sub("2.1", "Pemodelan Deret Waktu Tabular dan Validasi Kronologis"),
  body(`Peramalan jumlah penumpang transportasi publik per jam termasuk persoalan regresi deret waktu panel (*panel time-series regression*) yang memuat ratusan entitas spasial secara bersamaan. Berbeda dari data tabular independen, observasi pada jam dan hari yang berdekatan memiliki autokorelasi temporal kuat serta musiman ganda (siklus 24 jam harian dan siklus 168 jam mingguan) ${cite("hyndman")}. Karena itu, evaluasi model peramalan wajib memakai pemisahan data berbasis urutan waktu (*chronological split*) agar seluruh informasi pelatihan selalu mendahului periode validasi dan pengujian; pemisahan acak (*random k-fold*) melanggar kausalitas temporal dan membuat galat tampak terlalu rendah secara semu.`),
  body(`Pada pendekatan *machine learning* tabular, struktur temporal direpresentasikan ke dalam dua kelompok prediktor. Kelompok pertama adalah fitur kalender dan pengodean siklikal berbasis fungsi sinus dan kosinus seperti pada ${eqref()} untuk jam harian §h§ (serta pola serupa untuk hari dalam pekan dan bulan), yang menjaga kontinuitas batas waktu seperti pukul 23.00 ke pukul 00.00 atau Desember ke Januari.`),
  eq("x_{\\sin} = \\sin\\left(\\frac{2\\pi h}{24}\\right), \\quad x_{\\cos} = \\cos\\left(\\frac{2\\pi h}{24}\\right)"),
  body(`Kelompok kedua adalah fitur historis kausal berupa nilai jeda (*lag*) dan rata-rata bergerak (*rolling mean*) yang hanya membaca pengamatan masa lalu sebelum waktu target. Selain itu, data volume penumpang yang menceng kanan tajam lazim ditransformasi memakai ${eqref()} selama pelatihan agar variansnya lebih stabil dan stasiun bervolume kecil tidak tertutupi oleh gradien stasiun raksasa, lalu dikembalikan ke skala penumpang asli melalui fungsi baliknya.`),
  eq("y^{\\prime} = \\ln(1 + y), \\quad \\hat{y} = \\exp(\\hat{y}^{\\prime}) - 1"),

  sub("2.2", "Model Regresi yang Dibandingkan"),
  body("Untuk menilai apakah peningkatan kompleksitas algoritma benar-benar diperlukan pada data penumpang *subway* NYC, penelitian ini membandingkan empat model yang mewakili tiga paradigma pemodelan berbeda: regresi linear terregularisasi, ansambel pohon penguat gradien (*Gradient Boosted Decision Trees*, GBDT), dan jaringan saraf dalam (*deep learning*) tabular."),

  sub3("2.2.1", "Regresi *Ridge* (Keluarga Linear)"),
  body(`Regresi *Ridge* merupakan perluasan regresi linear kuadrat terkecil biasa dengan menambahkan penalti regularisasi L2 terhadap kuadrat bobot koefisien ${cite("ridge")}. Secara matematis, *Ridge* meminimalkan fungsi objektif pada ${eqref()}, dengan parameter §\\alpha > 0§ mengendalikan kekuatan penyusutan koefisien untuk menekan multikolinearitas dan *overfitting* pada ruang fitur berdimensi tinggi hasil *one-hot encoding* (OHE).`),
  eq("\\hat{w} = \\arg\\min_{w} \\left( \\|Xw - y^{\\prime}\\|_2^2 + \\alpha \\|w\\|_2^2 \\right)"),
  body(`Karena penalti L2 bergantung pada skala numerik tiap fitur, prediktor kontinu wajib distandardisasi terlebih dahulu menggunakan \`StandardScaler\` ${cite("sklearn")} yang di-*fit* semata-mata pada data latih. Keunggulan utama *Ridge* adalah kecepatan pelatihan dan inferensi yang sangat tinggi serta kestabilan solusi, sedangkan keterbatasannya bersifat aditif: tanpa pembuatan fitur interaksi manual, model linear tidak dapat memodelkan interaksi non-linear kompleks antara identitas stasiun, jam, dan hari.`),

  sub3("2.2.2", "*LightGBM* (GBDT *Leaf-Wise*)"),
  body(`*LightGBM* merupakan kerangka GBDT yang dirancang untuk efisiensi tinggi pada *dataset* berukuran jutaan baris ${cite("lgbm")}. Berbeda dari pohon klasik yang tumbuh merata per tingkat, *LightGBM* menerapkan strategi pertumbuhan *leaf-wise* (memilih daun dengan penurunan galat terbesar untuk dipecah terlebih dahulu) yang dibatasi oleh parameter \`num_leaves\` dan \`min_child_samples\` guna mencegah *overfitting*. Untuk mempercepat pencarian titik belah, *LightGBM* mengonversi fitur numerik menjadi histogram diskrit (\`max_bin\`) serta menyediakan penanganan fitur kategorikal bawaan dengan mengurutkan kategori berdasarkan rasio gradien terhadap Hessian pada tiap pembelahan. Mekanisme ini sangat cocok untuk 428 kompleks stasiun karena menghindari ledakan dimensi *one-hot* sekaligus menangkap interaksi non-linear tinggi secara otomatis tanpa memerlukan penskalaan fitur.`),

  sub3("2.2.3", "*XGBoost* (GBDT *Depth-Wise*)"),
  body(`*XGBoost* membangun ansambel pohon keputusan secara bertahap dengan mengoptimalkan aproksimasi ekspansi Taylor orde kedua pada ${eqref()}, memanfaatkan gradien orde pertama §g_i§, Hessian orde kedua §h_i§, serta suku regularisasi kompleksitas pohon §\\Omega(f_t)§ ${cite("xgb")}.`),
  eq("\\mathcal{L}^{(t)} = \\sum_{i=1}^{n} \\left[ g_i f_t(x_i) + \\frac{1}{2} h_i f_t^2(x_i) \\right] + \\Omega(f_t)"),
  body("Berbeda dari *LightGBM*, strategi pertumbuhan default *XGBoost* bersifat *depth-wise* (menumbuhkan seluruh node pada kedalaman yang sama hingga batas `max_depth` dengan syarat `min_child_weight`), yang sering menghasilkan struktur pohon lebih simetris dan terregularisasi kuat ketika menghadapi pergeseran distribusi data uji. Versi modern *XGBoost* mendukung metode histogram berbasis GPU (`tree_method=\"hist\"`, `device=\"cuda\"`) serta partisi kategorikal optimal bawaan (`enable_categorical=True`) sehingga pelatihan jutaan baris berlangsung dalam hitungan detik."),

  sub3("2.2.4", "*PyTorch Entity-Embedding MLP* (*Deep Learning* Tabular)"),
  body(`Jaringan saraf MLP standar sering kesulitan menangani fitur kategorikal berkardinalitas tinggi bila hanya mengandalkan OHE yang jarang (*sparse*). Pendekatan *entity embeddings* ${cite("emb")} mengatasi hal ini dengan memetakan setiap kategori diskrit ke vektor kontinu berdimensi rendah yang bobotnya dipelajari bersama selama *backpropagation*, sehingga stasiun-stasiun dengan ritme penumpang serupa menempati area berdekatan di ruang representasi. Arsitektur *Tabular Residual Network*-MLP (*ResNet*-MLP) menggabungkan vektor *embedding* tersebut dengan fitur numerik terstandardisasi lalu melewatkannya melalui blok residual (*skip connections*), *LayerNorm*, aktivasi *Sigmoid Linear Unit* (SiLU), *Dropout*, dan optimasi *AdamW* pada GPU. Meski ekspresif, studi perbandingan skala besar menunjukkan bahwa pada data tabular non-mulus atau saat terjadi pergeseran domain di luar rentang latih, model berbasis pohon masih kerap lebih stabil daripada jaringan saraf karena pohon melakukan pemotongan konstan per wilayah (*piecewise-constant*), sedangkan jaringan saraf cenderung mengekstrapolasi fungsi mulus secara berlebihan ${cite("grinsztajn")}. Ringkasan perbandingan keempat model tercantum pada ${tref()}.`),
  ...table("Ringkasan Karakteristik Empat Model Regresi yang Dibandingkan", [1350, 1400, 1750, 1750, 2776],
    ["Model", "Keluarga", "Penanganan Kategori", "Penskalaan", "Karakteristik Utama"], [
      ["`Ridge`", "Linear (L2)", "*One-Hot Encoding* (jarang)", "Wajib (`StandardScaler`)", "Sangat cepat dan stabil; aditif sehingga lemah menangkap interaksi non-linear tanpa *lag*"],
      ["`LightGBM`", "GBDT (*Leaf-Wise*)", "Native kategorikal (Fisher)", "Tidak perlu (*rank-invariant*)", "Memecah daun dengan penurunan galat terbesar; sangat efisien pada interaksi stasiun-jam"],
      ["`XGBoost`", "GBDT (*Depth-Wise*)", "Native kategorikal GPU `hist`", "Tidak perlu (*rank-invariant*)", "Pohon simetris terregularisasi L2 + aproksimasi orde kedua; sangat cepat di GPU Tesla T4"],
      ["`PyTorch_MLP`", "*Deep Learning* Tabular", "*Entity Embeddings* terlatih", "Wajib (`StandardScaler`)", "Dua blok residual + *LayerNorm* + *SiLU*; representasi kontinu namun sensitif terhadap ekstrapolasi luar domain"],
    ], { fontSize: 16, compact: true }),

  sub("2.3", "Metrik Evaluasi Regresi Multi-Skala dan *Baseline*"),
  body(`Pemilihan metrik evaluasi harus selaras dengan sifat sebaran target dan tujuan operasional ${cite("hyndman")}. Pada volume penumpang yang membentang empat orde besaran, satu metrik tunggal dapat menyesatkan: *Root Mean Squared Error* (RMSE) skala asli didominasi stasiun pusat bervolume puluhan ribu, sedangkan *Mean Absolute Percentage Error* (MAPE) tidak stabil saat volume dini hari hanya 1—5 penumpang. Evaluasi karena itu memadukan *Root Mean Squared Logarithmic Error* (RMSLE) pada ${eqref()} dan koefisien determinasi logaritmik (§R^2_{\\log}§) bersama *Weighted Absolute Percentage Error* (WAPE) pada ${eqref(2)}, *Mean Absolute Error* (MAE), RMSE, dan *Symmetric Mean Absolute Percentage Error* (SMAPE) pada ${tref()}.`),
  eq("\\text{RMSLE} = \\sqrt{\\frac{1}{n} \\sum_{i=1}^{n} \\left( \\ln(1 + \\hat{y}_i) - \\ln(1 + y_i) \\right)^2}"),
  eq("\\text{WAPE} = \\frac{\\sum_{i=1}^{n} |y_i - \\hat{y}_i|}{\\sum_{i=1}^{n} y_i} \\times 100\\%"),
  body("Selain itu, setiap model *machine learning* wajib diuji terhadap *baseline* tanpa pelatihan, yaitu median historis per stasiun-jam dan *Seasonal Naive* (§\\hat{y}_t = y_{t-168}§, menyalin jam yang sama sepekan lalu), untuk membuktikan nilai tambah nyata pembelajaran mesin."),
  ...table("Ringkasan Metrik Evaluasi Regresi pada Skala Logaritmik dan Skala Asli", [1300, 1250, 3250, 3226],
    ["Metrik", "Skala", "Formulasi", "Alasan Penggunaan"], [
      ["RMSLE", "Logaritmik", "§\\sqrt{\\frac{1}{n}\\sum (\\hat{y}^{\\prime}_i - y^{\\prime}_i)^2}§", "Metrik seleksi utama; menilai galat relatif secara adil antara stasiun kecil dan hub raksasa"],
      ["§R^2_{\\log}§", "Logaritmik", "§1 - \\frac{\\sum (y^{\\prime}_i - \\hat{y}^{\\prime}_i)^2}{\\sum (y^{\\prime}_i - \\bar{y}^{\\prime})^2}§", "Mengukur kebaikan suai (*goodness of fit*) lintas seluruh skala volume penumpang"],
      ["MAE\nRMSE", "Penumpang asli", "§\\frac{1}{n}\\sum |y_i - \\hat{y}_i|§\n§\\sqrt{\\frac{1}{n}\\sum (y_i - \\hat{y}_i)^2}§", "Mengukur besar meleset operasional dalam satuan orang per jam-stasiun"],
      ["WAPE", "Penumpang asli", "§\\frac{\\sum |y_i - \\hat{y}_i|}{\\sum y_i} \\times 100\\%§", "Pengganti MAPE yang stabil; menyatakan persen galat total terhadap arus penumpang sistem"],
      ["SMAPE", "Penumpang asli", "§\\frac{1}{n}\\sum \\frac{2|y_i - \\hat{y}_i|}{|y_i| + |\\hat{y}_i|} \\times 100\\%§", "Galat persentase simetris per observasi pada rentang 0%—200%"],
    ], { fontSize: 16, compact: true }),

  sub("2.4", "Interpretabilitas Model dengan TreeSHAP"),
  body(`Model ansambel pohon memiliki akurasi tinggi namun tidak sejelas koefisien regresi linear ketika dijelaskan kepada pemangku kepentingan. Pendekatan *SHapley Additive exPlanations* (SHAP) menguraikan setiap prediksi model sebagai penjumlahan nilai dasar §\\phi_0§ dan kontribusi aditif masing-masing fitur §\\phi_j(x)§ pada ${eqref()} berdasarkan nilai Shapley dari teori permainan kooperatif, yang memenuhi sifat akurasi lokal, konsistensi, dan ketiadaan kontribusi bagi fitur tak terpakai.`),
  eq("f(x) = \\phi_0 + \\sum_{j=1}^{p} \\phi_j(x)"),
  body(`Khusus untuk model berbasis pohon keputusan, algoritma exact TreeSHAP menghitung nilai Shapley eksak dalam waktu polinomial (bukan aproksimasi acak) ${cite("treeshap")}, sehingga rata-rata nilai mutlak SHAP (\`mean |SHAP|\`) pada data uji memberikan ukuran global yang tepercaya tentang seberapa besar tiap fitur menggeser prediksi \`log_ridership\`.`),

  bab("III", "HASIL DAN PEMBAHASAN"),
  sub("3.1", "Pengumpulan Data Terkunci dan Validasi Server"),
  body(`Sesuai prinsip reproduksibilitas pada Tugas Besar UTS, setiap *query* *Socrata Query Language* (SoQL) ${cite("soql")} yang dikirim ke *Socrata Open Data Application Programming Interface* (SODA API) memeriksa *header* \`Last-Modified\` ${cite("headers")} terlebih dahulu agar potongan data tidak tercampur lintas rilis mingguan MTA ${cite("overview")}. Karena satuan prediksi berada pada tingkat jam-stasiun dan kolom \`transfers\` tidak diikutkan demi mencegah kebocoran target, agregasi \`sum(ridership)\` per \`(transit_timestamp, station_complex_id, borough)\` dijalankan langsung di sisi server dalam 25 potongan dua mingguan. Langkah ini secara matematis identik dengan mengunduh seluruh ${n(META.server_raw_rows)} baris mentah lalu menjumlahkannya secara lokal karena setiap \`station_complex_id\` berpasangan unik 1-ke-1 dengan satu \`borough\`, namun mempercepat pengunduhan hingga selesai dalam ${n(META.elapsed_sec, 1)} detik.`),
  body(`Validasi harian mencocokkan total penumpang lokal terhadap ringkasan server MTA dan menghasilkan kecocokan sempurna pada ${n(META.reconciled_days[0])} dari ${n(META.reconciled_days[1])} hari dengan total ${n(META.server_total_ridership)} penumpang. Seluruh pemeriksaan kualitas lolos tanpa pelanggaran, mencakup nol nilai kosong, hitungan bilangan bulat minimal satu, stempel waktu tepat di awal jam, nol kunci jam-stasiun ganda, serta pemetaan stasiun ke *borough* yang selalu tunggal. Sebanyak ${n(META.dst_station_hours_excluded)} baris jam ganda *Daylight Saving Time* (DST) pada 1 November 2026 pukul 01.00 dikecualikan agar konsisten dengan UTS, menghasilkan ${n(META.station_hours_modeling)} baris pemodelan pada ${n(META.unique_stations)} kompleks stasiun dan ${n(META.unique_hours)} jam unik.`),
  body(`Dari ${n(META.grid_possible)} kombinasi jam-stasiun yang mungkin, terdapat ${n(META.grid_absent)} sel absen atau ${pct(META.grid_absent_pct)}. Karena kamus data MTA ${cite("dictionary")} tidak membedakan antara ketiadaan penumpang dan penutupan stasiun sementara seperti pekerjaan rel akhir pekan, sel absen tidak diimputasi paksa menjadi nol agar model tidak mempelajari angka nol semu. Ringkasan data dan lingkungan eksekusi tercantum pada ${tref()}.`),
  ...table("Ringkasan Data Hasil Ingesti dan Lingkungan Eksekusi", [3100, 5926], ["Komponen", "Keterangan Terverifikasi"], [
    ["*Snapshot* MTA terkunci", `\`${META.version_last_modified}\` (1 Jan—10 Des 2026, ${n(META.days)} hari)`],
    ["Rekonsiliasi server", `${n(META.reconciled_days[0])} / ${n(META.reconciled_days[1])} hari identik (${n(META.server_raw_rows)} baris mentah, ${n(META.server_total_ridership)} penumpang)`],
    ["Tabel pemodelan bersih", `${n(META.station_hours_modeling)} baris jam-stasiun (tanpa ${n(META.dst_station_hours_excluded)} baris DST; ${n(META.unique_stations)} kompleks; ${n(META.parquet_size_mb, 2)} MB Parquet)`],
    ["Sel absen pada kisi", `${n(META.grid_absent)} dari ${n(META.grid_possible)} sel (${pct(META.grid_absent_pct)}), tidak diimputasi nol semu`],
    ["*Skewness* target", `${n(META.skew_raw, 2)} pada \`ridership\` mentah turun menjadi ${n(META.skew_log, 2)} pada \`log1p(ridership)\``],
    ["Lingkungan komputasi", `Google Colab GPU ${R.gpu_name} (\`torch 2.14.1+cu130\`, \`xgboost 3.4.1\`, \`lightgbm 4.6.0\`, \`scikit-learn 1.6.1\`, \`SEED = 42\`)`],
  ]),

  sub("3.2", "Rekayasa Fitur dan Pemisahan Kronologis"),
  sub3("3.2.1", "Skenario A (Tanpa *Lag*) dan Skenario B (Dengan *Lag*)"),
  body(`Pemodelan dibandingkan pada dua skenario fitur yang sekaligus berfungsi sebagai studi ablasi untuk mengukur nilai tambah informasi historis. Skenario A hanya memakai fitur yang selalu diketahui jauh hari sebelumnya, yaitu identitas kompleks stasiun, *borough*, koordinat lintang dan bujur, komponen kalender, pasangan siklikal sinus-kosinus untuk jam, hari, dan bulan agar batas periodik (seperti pukul 23.00 ke 00.00 dan Desember ke Januari) tersambung mulus, serta indikator biner 11 hari libur federal resmi AS tahun 2026 dari *U.S. Office of Personnel Management* (OPM) ${cite("opm")}. Skenario ini mewakili perencanaan jadwal armada jangka panjang beberapa pekan ke depan.`),
  body(`Skenario B menambahkan enam fitur historis yang dibangun secara kausal ketat pada kisi hari kalender penuh per kompleks stasiun dan jam berupa tensor 3 dimensi berukuran 428 × 24 × 344 hari. Dengan kisi kalender tersebut, jeda 24 jam pada \`lag_24h\` dan 168 jam pada \`lag_168h\` tetap menunjuk tepat satu hari dan tujuh hari sebelumnya meskipun terdapat sel absen di antaranya. Nilai *lag* yang absen, yaitu sebesar ${pct(S.lag_24h_missing_pct)} pada \`lag_24h\` dan ${pct(S.lag_168h_missing_pct)} pada \`lag_168h\`, ditandai lewat dua indikator biner lalu diisi menggunakan median tiap pasangan stasiun dan jam yang dihitung semata-mata dari data latih agar tidak terjadi kebocoran statistik masa depan. Rincian seluruh fitur tercantum pada ${tref()}.`),
  ...table("Rincian Fitur pada Skenario A dan Skenario B", [1850, 2900, 4276], ["Kelompok", "Nama Fitur", "Peran dan Cakupan Skenario"], [
    ["Lokasi (4)", "`station_complex_id`, `borough`, `latitude`, `longitude`", "Skenario A & B: menangkap skala dasar tiap kompleks dan sebaran geografis NYC"],
    ["Kalender (5)", "`hour`, `day_of_week`, `is_weekend`, `month`, `is_us_holiday`", "Skenario A & B: ritme harian, akhir pekan, tren bulanan, dan hari libur federal OPM 2026"],
    ["Siklikal (6)", "`hour_sin/cos`, `dow_sin/cos`, `month_sin/cos`", "Skenario A & B: representasi periodik kontinu bagi model linear dan jaringan saraf"],
    ["Historis kausal (4)", "`lag_24h`, `lag_168h`, `roll_7d_same_hour`, `roll_4w_same_dow_hour`", "Khusus Skenario B: histori masa lalu tepat pada skala `log1p(ridership)` di jam dan stasiun sama"],
    ["Indikator absen (2)", "`lag_24h_missing`, `lag_168h_missing`", "Khusus Skenario B: menandai observasi yang histori 24 jam atau 168 jam sebelumnya absen di MTA"],
  ]),

  sub3("3.2.2", "Pemisahan Data Kronologis"),
  body("Karena volume penumpang per jam memiliki autokorelasi kuat antarjam yang berdekatan, pemisahan acak (*random k-fold*) akan membocorkan informasi hari yang sama ke data latih dan menghasilkan metrik yang terlalu optimistis. Oleh karena itu, data dibagi secara kronologis ketat. Pekan pertama pada 1—7 Januari 2026 dipakai semata-mata sebagai masa pemanasan untuk mengisi `lag_168h` awal lalu dibuang secara seragam dari Skenario A maupun Skenario B agar kedua skenario dievaluasi pada baris yang sama persis. Seluruh *hyperparameter tuning*, *early stopping*, dan pemilihan model dilakukan pada partisi *Validation* bulan Oktober 2026, sedangkan partisi *Test* pada 1 November—10 Desember 2026 dibekukan hingga evaluasi akhir seperti dirangkum pada " + `${tref()}.`),
  ...table("Pembagian Kronologis Data Pemodelan", [1750, 2350, 950, 1250, 2726], ["Partisi", "Rentang Tanggal", "Hari", "Baris", "Fungsi"], [
    ["*Warmup*", "1 Jan—7 Jan 2026", "7", n(S.warmup_dropped_rows), "Mengisi `lag_168h` awal; dibuang seragam di A & B"],
    ["*Train*", "8 Jan—30 Sep 2026", "266", n(S.train_rows), "Pelatihan model, *fitting* `StandardScaler`, dan median imputasi *lag*"],
    ["*Validation*", "1 Okt—31 Okt 2026", "31", n(S.val_rows), "*Tuning*, *early stopping*, dan seleksi model (mencakup Columbus Day)"],
    ["*Test*", "1 Nov—10 Des 2026", "40", n(S.test_rows), "Evaluasi akhir tahanan (Veterans Day, Thanksgiving, Black Friday)"],
  ], { numeric: [2, 3] }),

  sub("3.3", "Evaluasi *Baseline* Tanpa Pelatihan"),
  body(`Sebelum melatih keempat model *machine learning*, dua *baseline* tanpa pelatihan pada subbab 2.3 diukur terlebih dahulu pada partisi *Validation* dan *Test* memakai seluruh metrik multi-skala. Hasil pada ${tref()} menunjukkan bahwa *Seasonal Naive* berbasis \`lag_168h\` cukup kuat pada bulan normal Oktober dengan WAPE ${pct(B_NAIVE.val.wape_pct)}, tetapi melesat naik ke WAPE ${pct(B_NAIVE.test.wape_pct)} dan RMSLE ${n(B_NAIVE.test.rmsle, 4)} pada November—Desember akibat guncangan pekan libur Thanksgiving. Sementara itu, *baseline* median jam-stasiun mencatat WAPE ${pct(B_MED.test.wape_pct)} dan RMSLE ${n(B_MED.test.rmsle, 4)} pada periode uji yang sama.`),
  ...table("Kinerja *Baseline* Tanpa Pelatihan pada Partisi *Validation* dan *Test*", [2300, 950, 1000, 1000, 950, 950, 950, 926],
    ["*Baseline*", "Partisi", "RMSLE", "§R^2_{\\log}§", "MAE", "RMSE", "WAPE", "SMAPE"], [
      ["Station-Hour Median", "*Val*", n(B_MED.val.rmsle, 4), n(B_MED.val.r2_log, 4), n(B_MED.val.mae, 2), n(B_MED.val.rmse, 2), pct(B_MED.val.wape_pct), pct(B_MED.val.smape_pct)],
      ["Station-Hour Median", "*Test*", n(B_MED.test.rmsle, 4), n(B_MED.test.r2_log, 4), n(B_MED.test.mae, 2), n(B_MED.test.rmse, 2), pct(B_MED.test.wape_pct), pct(B_MED.test.smape_pct)],
      ["Seasonal Naive (168h)", "*Val*", n(B_NAIVE.val.rmsle, 4), n(B_NAIVE.val.r2_log, 4), n(B_NAIVE.val.mae, 2), n(B_NAIVE.val.rmse, 2), pct(B_NAIVE.val.wape_pct), pct(B_NAIVE.val.smape_pct)],
      ["Seasonal Naive (168h)", "*Test*", n(B_NAIVE.test.rmsle, 4), n(B_NAIVE.test.r2_log, 4), n(B_NAIVE.test.mae, 2), n(B_NAIVE.test.rmse, 2), pct(B_NAIVE.test.wape_pct), pct(B_NAIVE.test.smape_pct)],
    ], { numeric: [2, 3, 4, 5, 6, 7] }),

  sub("3.4", "Perancangan dan *Tuning* Empat Model Lintas Keluarga"),
  body(`Empat model dari tiga keluarga algoritma berbeda dibandingkan secara setara untuk memastikan peningkatan akurasi memang lahir dari kapasitas pemodelan yang tepat. Keluarga pertama adalah regresi linear terregularisasi L2 \`Ridge\` ${cite("sklearn")} dengan OHE untuk \`station_complex_id\`, \`borough\`, \`hour\`, dan \`day_of_week\` serta \`StandardScaler\` khusus pada fitur kontinu (di-*fit* semata-mata pada *Train*). Keluarga kedua adalah GBDT yang diwakili dua strategi pertumbuhan pohon berbeda, yakni \`LightGBM\` dengan pertumbuhan *leaf-wise* dan dukungan kategori bawaan untuk 428 stasiun pada *Central Processing Unit* (CPU) ${cite("lgbm")}, serta \`XGBoost\` dengan pertumbuhan *depth-wise* metode \`hist\` dan \`enable_categorical=True\` pada GPU Tesla T4 ${cite("xgb")}; keduanya tidak memerlukan penskalaan fitur karena sifat pohon yang *rank-invariant*.`),
  body(`Keluarga ketiga adalah *deep learning* tabular \`PyTorch Entity-Embedding ResNet-MLP\` pada GPU Tesla T4 yang memetakan variabel kategori berkardinalitas tinggi ke vektor *embedding* terlatih ${cite("emb")}, dengan dimensi 16 untuk \`station_complex_id\`, 6 untuk \`hour\`, serta masing-masing 3 untuk \`day_of_week\` dan \`borough\`. Vektor tersebut digabungkan dengan fitur numerik terstandardisasi lalu diproses melalui dua blok residual yang dilengkapi *LayerNorm*, aktivasi *SiLU*, *Dropout* 0,10, optimasi *AdamW*, dan penjadwal *CosineAnnealingLR*. Variabel \`month\` sengaja tidak dimasukkan ke OHE pada \`Ridge\` maupun *embedding* diskrit pada \`PyTorch MLP\` karena bulan Oktober—Desember tidak muncul selama pelatihan Januari—September; musiman tahunan diwakili oleh pasangan siklikal kontinu \`month_sin\` dan \`month_cos\`. Konfigurasi terbaik tiap model berdasarkan *Validation RMSLE* tercantum pada ${tref()}, sedangkan kurva pembelajaran \`PyTorch MLP\` ditampilkan pada ${fref()}.`),
  ...table("Konfigurasi Terbaik Hasil *Tuning* Berdasarkan *Validation RMSLE*", [1600, 950, 4476, 1000, 1000],
    ["Model", "Skenario", "Konfigurasi Terbaik (*Grid* / *Early Stopping*)", "Val RMSLE", "Latih (dtk)"], [
      ["`Ridge`", "A", "`alpha = 0,1`, solver `lsqr`, 474 fitur terenkode (OHE + scaler)", n(SA.Ridge.val.rmsle, 4), n(SA.Ridge.train_time_sec, 2)],
      ["`LightGBM`", "A", "`num_leaves = 255`, `min_child_samples = 120`, `lr = 0,10`, iterasi terbaik 206", n(SA.LightGBM.val.rmsle, 4), n(SA.LightGBM.train_time_sec, 2)],
      ["`XGBoost`", "A", "`max_depth = 10`, `min_child_weight = 80`, `lr = 0,08`, GPU `hist`, iterasi 160", n(SA.XGBoost.val.rmsle, 4), n(SA.XGBoost.train_time_sec, 2)],
      ["`PyTorch_MLP`", "A", "`hidden = 256`, `lr = 1,5e-3`, 282.997 parameter, *epoch* terbaik 22", n(SA.PyTorch_MLP.val.rmsle, 4), n(SA.PyTorch_MLP.train_time_sec, 2)],
      ["`Ridge`", "B", "`alpha = 0,1`, solver `lsqr`, 480 fitur terenkode (+ 6 fitur *lag*)", n(SB.Ridge.val.rmsle, 4), n(SB.Ridge.train_time_sec, 2)],
      ["`LightGBM`", "B", "`num_leaves = 255`, `min_child_samples = 120`, `lr = 0,10`, iterasi terbaik 57", n(SB.LightGBM.val.rmsle, 4), n(SB.LightGBM.train_time_sec, 2)],
      ["`XGBoost`", "B", "`max_depth = 10`, `min_child_weight = 80`, `lr = 0,08`, GPU `hist`, iterasi 66", n(SB.XGBoost.val.rmsle, 4), n(SB.XGBoost.train_time_sec, 2)],
      ["`PyTorch_MLP`", "B", "`hidden = 128`, `lr = 2e-3`, 80.245 parameter, *epoch* terbaik 7", n(SB.PyTorch_MLP.val.rmsle, 4), n(SB.PyTorch_MLP.train_time_sec, 2)],
    ], { numeric: [3, 4], fontSize: 17 }),
  ...figure("fig_02_pytorch_learning_curves.png", "Kurva Pembelajaran *PyTorch Entity-Embedding MLP* pada Skenario A dan Skenario B", "Kurva train dan validation RMSLE PyTorch MLP", { widthIn: 5.5 }),
  body("Keberadaan fitur historis pada Skenario B mempercepat konvergensi seluruh model iteratif secara drastis. Jumlah pohon `LightGBM` menyusut dari 206 menjadi 57 pohon dan `XGBoost` turun dari 160 menjadi 66 pohon, sedangkan `PyTorch MLP` sudah mencapai titik optimum validasi pada *epoch* ke-7 dengan arsitektur jauh lebih ramping, yakni 80.245 parameter berbanding 282.997 parameter pada Skenario A."),

  sub("3.5", "Perbandingan Kinerja Model"),
  body(`Evaluasi lengkap keempat model pada 403.604 baris data *Test* periode 1 November—10 Desember 2026 dirangkum pada ${tref()} dan divisualisasikan pada ${fref()}.`),
  ...table("Perbandingan Evaluasi Keempat Model pada Data Uji (*Test*: 1 Nov—10 Des 2026)", [1450, 620, 920, 920, 880, 920, 880, 900, 770, 766],
    ["Model", "Sken.", "Val RMSLE", "Test RMSLE", "§R^2_{\\log}§", "MAE", "RMSE", "WAPE", "Latih (dtk)", "Infer (dtk)"], [
      ["`Ridge`", "A", n(SA.Ridge.val.rmsle, 4), n(SA.Ridge.test.rmsle, 4), n(SA.Ridge.test.r2_log, 4), n(SA.Ridge.test.mae, 2), n(SA.Ridge.test.rmse, 2), pct(SA.Ridge.test.wape_pct), n(SA.Ridge.train_time_sec, 2), n(SA.Ridge.infer_time_sec, 3)],
      ["`LightGBM`", "A", n(SA.LightGBM.val.rmsle, 4), `**${n(SA.LightGBM.test.rmsle, 4)}**`, `**${n(SA.LightGBM.test.r2_log, 4)}**`, n(SA.LightGBM.test.mae, 2), n(SA.LightGBM.test.rmse, 2), pct(SA.LightGBM.test.wape_pct), n(SA.LightGBM.train_time_sec, 2), n(SA.LightGBM.infer_time_sec, 3)],
      ["`XGBoost`", "A", `**${n(SA.XGBoost.val.rmsle, 4)}**`, n(SA.XGBoost.test.rmsle, 4), n(SA.XGBoost.test.r2_log, 4), `**${n(SA.XGBoost.test.mae, 2)}**`, `**${n(SA.XGBoost.test.rmse, 2)}**`, `**${pct(SA.XGBoost.test.wape_pct)}**`, n(SA.XGBoost.train_time_sec, 2), n(SA.XGBoost.infer_time_sec, 3)],
      ["`PyTorch_MLP`", "A", n(SA.PyTorch_MLP.val.rmsle, 4), n(SA.PyTorch_MLP.test.rmsle, 4), n(SA.PyTorch_MLP.test.r2_log, 4), n(SA.PyTorch_MLP.test.mae, 2), n(SA.PyTorch_MLP.test.rmse, 2), pct(SA.PyTorch_MLP.test.wape_pct), n(SA.PyTorch_MLP.train_time_sec, 2), n(SA.PyTorch_MLP.infer_time_sec, 3)],
      ["`Ridge`", "B", n(SB.Ridge.val.rmsle, 4), n(SB.Ridge.test.rmsle, 4), n(SB.Ridge.test.r2_log, 4), n(SB.Ridge.test.mae, 2), n(SB.Ridge.test.rmse, 2), pct(SB.Ridge.test.wape_pct), n(SB.Ridge.train_time_sec, 2), n(SB.Ridge.infer_time_sec, 3)],
      ["`LightGBM`", "B", `**${n(SB.LightGBM.val.rmsle, 4)}**`, n(SB.LightGBM.test.rmsle, 4), n(SB.LightGBM.test.r2_log, 4), n(SB.LightGBM.test.mae, 2), n(SB.LightGBM.test.rmse, 2), pct(SB.LightGBM.test.wape_pct), n(SB.LightGBM.train_time_sec, 2), n(SB.LightGBM.infer_time_sec, 3)],
      ["`XGBoost`", "B", n(SB.XGBoost.val.rmsle, 4), `**${n(SB.XGBoost.test.rmsle, 4)}**`, `**${n(SB.XGBoost.test.r2_log, 4)}**`, `**${n(SB.XGBoost.test.mae, 2)}**`, `**${n(SB.XGBoost.test.rmse, 2)}**`, `**${pct(SB.XGBoost.test.wape_pct)}**`, n(SB.XGBoost.train_time_sec, 2), n(SB.XGBoost.infer_time_sec, 3)],
      ["`PyTorch_MLP`", "B", n(SB.PyTorch_MLP.val.rmsle, 4), n(SB.PyTorch_MLP.test.rmsle, 4), n(SB.PyTorch_MLP.test.r2_log, 4), n(SB.PyTorch_MLP.test.mae, 2), n(SB.PyTorch_MLP.test.rmse, 2), pct(SB.PyTorch_MLP.test.wape_pct), n(SB.PyTorch_MLP.train_time_sec, 2), n(SB.PyTorch_MLP.infer_time_sec, 3)],
    ], { numeric: [2, 3, 4, 5, 6, 7, 8, 9], fontSize: 16 }),
  ...figure("fig_01_model_comparison.png", "Perbandingan *Test RMSLE* dan *Test WAPE* Keempat Model pada Skenario A dan Skenario B", "Diagram batang perbandingan Test RMSLE dan WAPE 4 model", { widthIn: 5.5 }),
  body(`Pada Skenario A tanpa fitur historis, \`Ridge\` tertinggal jauh dengan *Test RMSLE* ${n(SA.Ridge.test.rmsle, 4)} dan WAPE ${pct(SA.Ridge.test.wape_pct)}, bahkan masih di bawah *baseline* median jam-stasiun yang mencatat RMSLE ${n(B_MED.test.rmsle, 4)}. Keterbatasan ini bersifat struktural karena regresi linear aditif hanya menjumlahkan efek utama stasiun, jam, dan hari secara terpisah sehingga gagal menangkap perbedaan kurva jam antara stasiun perkantoran di Manhattan dan stasiun permukiman. Begitu beralih ke keluarga non-linear GBDT, galat langsung terpangkas hampir separuh. Model \`XGBoost\` meraih *Validation RMSLE* terbaik sebesar ${n(SA.XGBoost.val.rmsle, 4)} dan memimpin di skala penumpang asli pada *Test* dengan MAE ${n(SA.XGBoost.test.mae, 2)} serta WAPE ${pct(SA.XGBoost.test.wape_pct)} dalam waktu latih hanya ${n(SA.XGBoost.train_time_sec, 2)} detik di GPU T4, sedangkan \`LightGBM\` unggul tipis 0,0010 pada *Test RMSLE* dengan nilai ${n(SA.LightGBM.test.rmsle, 4)} berbanding ${n(SA.XGBoost.test.rmsle, 4)}.`),
  body(`Pada Skenario B dengan fitur *lag* kausal, seluruh keluarga model mengalami perbaikan tajam. Lompatan terbesar terjadi pada \`Ridge\` yang memangkas *Test RMSLE* sebesar ${pct(ridgeDropPct, 1)}, dari ${n(SA.Ridge.test.rmsle, 4)} menjadi ${n(SB.Ridge.test.rmsle, 4)}, serta menekan WAPE hingga ${pct(SB.Ridge.test.wape_pct)} dalam ${n(SB.Ridge.train_time_sec, 2)} detik pelatihan karena fitur historis per stasiun-jam secara implisit sudah memuat interaksi lokasi dan waktu. Pada jajaran teratas, \`LightGBM\` meraih *Validation RMSLE* terendah sebesar ${n(SB.LightGBM.val.rmsle, 4)} dengan *Test WAPE* ${pct(SB.LightGBM.test.wape_pct)}. Namun pada evaluasi akhir data uji, \`XGBoost\` unggul di seluruh tujuh metrik pada ${tref(0)}, termasuk *Test RMSLE* ${n(SB.XGBoost.test.rmsle, 4)} dan WAPE ${pct(SB.XGBoost.test.wape_pct)}, sekaligus memangkas galat *Seasonal Naive* sebesar ${pct(rmsleDropNaivePct, 1)}. Waktu latihnya di GPU juga 4,3 kali lebih cepat daripada \`LightGBM\` di CPU, yaitu ${n(SB.XGBoost.train_time_sec, 2)} detik berbanding ${n(SB.LightGBM.train_time_sec, 2)} detik.`),
  body(`Temuan metodologis menarik juga muncul pada \`PyTorch MLP\`. Pada bulan validasi Oktober, kinerjanya nyaris menyamai GBDT dengan *Validation RMSLE* sebesar ${n(SA.PyTorch_MLP.val.rmsle, 4)} pada Skenario A dan ${n(SB.PyTorch_MLP.val.rmsle, 4)} pada Skenario B. Namun saat diuji pada November—Desember, galatnya melebar lebih cepat menjadi ${n(SA.PyTorch_MLP.test.rmsle, 4)} pada Skenario A dan ${n(SB.PyTorch_MLP.test.rmsle, 4)} pada Skenario B. Karena data latih hanya mencakup sembilan bulan atau tiga perempat siklus tahunan, jaringan saraf yang mengekstrapolasi gelombang mulus \`month_sin\` dan \`month_cos\` ke kuadran keempat mengalami pergeseran halus. Sebaliknya, pohon keputusan pada GBDT secara alami menahan nilai pada batas daun terakhir (*piecewise-constant clamping*), sejalan dengan literatur keunggulan model berbasis pohon pada data tabular ${cite("grinsztajn")}.`),

  sub("3.6", "Uji Ablasi dan Diagnostik Keputusan Desain"),
  body(`Tiga eksperimen kontrol dijalankan pada kondisi terkendali untuk menguji keputusan prapemrosesan dan representasi fitur. Pertama, \`LightGBM\` Skenario A dilatih langsung pada \`ridership\` mentah dengan *hyperparameter* identik lalu dibandingkan terhadap target \`log1p(ridership)\`. Kedua, \`LightGBM\` Skenario A dilatih ulang tanpa kolom \`is_us_holiday\` untuk mengukur kontribusi indikator hari libur federal baik pada seluruh data uji maupun khusus pada ${n(AB_HOL.n_holiday_test_rows)} baris hari libur federal di periode *Test* (*Veterans Day* dan *Thanksgiving*). Ketiga, diagnostik pada \`PyTorch MLP\` membandingkan percobaan awal yang memakai *embedding* diskrit \`nn.Embedding(12, 4)\` untuk variabel \`month\` yang bersifat *out-of-vocabulary* (OOV) pada bulan uji terhadap konfigurasi final yang hanya menggunakan harmonik siklikal \`month_sin\`/\`month_cos\`. Hasil seluruh uji tercantum pada ${tref()}.`),
  ...table("Hasil Uji Ablasi dan Diagnostik Keputusan Desain pada Data Uji (*Test*)", [3300, 1100, 1100, 1100, 1200, 1226],
    ["Skenario Kontrol / Variasi", "RMSLE", "§R^2_{\\log}§", "MAE", "WAPE", "SMAPE"], [
      ["Ablasi 1: `LightGBM` A target `ridership` mentah", n(AB_TT.train_on_raw_ridership.rmsle, 4), n(AB_TT.train_on_raw_ridership.r2_log, 4), n(AB_TT.train_on_raw_ridership.mae, 2), pct(AB_TT.train_on_raw_ridership.wape_pct), pct(AB_TT.train_on_raw_ridership.smape_pct)],
      ["Ablasi 1: `LightGBM` A target `log1p(ridership)`", `**${n(AB_TT.train_on_log_ridership.rmsle, 4)}**`, `**${n(AB_TT.train_on_log_ridership.r2_log, 4)}**`, n(AB_TT.train_on_log_ridership.mae, 2), pct(AB_TT.train_on_log_ridership.wape_pct), `**${pct(AB_TT.train_on_log_ridership.smape_pct)}**`],
      ["Ablasi 2: Seluruh *Test* tanpa `is_us_holiday`", n(AB_HOL.all_test_without_holiday.rmsle, 4), n(AB_HOL.all_test_without_holiday.r2_log, 4), n(AB_HOL.all_test_without_holiday.mae, 2), pct(AB_HOL.all_test_without_holiday.wape_pct), pct(AB_HOL.all_test_without_holiday.smape_pct)],
      ["Ablasi 2: Seluruh *Test* dengan `is_us_holiday`", `**${n(AB_HOL.all_test_with_holiday.rmsle, 4)}**`, `**${n(AB_HOL.all_test_with_holiday.r2_log, 4)}**`, `**${n(AB_HOL.all_test_with_holiday.mae, 2)}**`, `**${pct(AB_HOL.all_test_with_holiday.wape_pct)}**`, `**${pct(AB_HOL.all_test_with_holiday.smape_pct)}**`],
      ["Ablasi 2: Khusus 2 hari libur *Test* tanpa fitur", n(AB_HOL.holidays_only_without_feature.rmsle, 4), n(AB_HOL.holidays_only_without_feature.r2_log, 4), n(AB_HOL.holidays_only_without_feature.mae, 2), pct(AB_HOL.holidays_only_without_feature.wape_pct), pct(AB_HOL.holidays_only_without_feature.smape_pct)],
      ["Ablasi 2: Khusus 2 hari libur *Test* dengan fitur", `**${n(AB_HOL.holidays_only_with_feature.rmsle, 4)}**`, `**${n(AB_HOL.holidays_only_with_feature.r2_log, 4)}**`, `**${n(AB_HOL.holidays_only_with_feature.mae, 2)}**`, `**${pct(AB_HOL.holidays_only_with_feature.wape_pct)}**`, `**${pct(AB_HOL.holidays_only_with_feature.smape_pct)}**`],
      ["Diagnostik 3: `PyTorch MLP` A dengan `emb_mo` OOV", n(AB_OOV.A_with_oov_month_emb.rmsle, 4), n(AB_OOV.A_with_oov_month_emb.r2_log, 4), n(AB_OOV.A_with_oov_month_emb.mae, 2), pct(AB_OOV.A_with_oov_month_emb.wape_pct), pct(AB_OOV.A_with_oov_month_emb.smape_pct)],
      ["Diagnostik 3: `PyTorch MLP` A tanpa `emb_mo`", `**${n(AB_OOV.A_fixed_cyclical_month.rmsle, 4)}**`, `**${n(AB_OOV.A_fixed_cyclical_month.r2_log, 4)}**`, `**${n(AB_OOV.A_fixed_cyclical_month.mae, 2)}**`, `**${pct(AB_OOV.A_fixed_cyclical_month.wape_pct)}**`, `**${pct(AB_OOV.A_fixed_cyclical_month.smape_pct)}**`],
      ["Diagnostik 3: `PyTorch MLP` B dengan `emb_mo` OOV", n(AB_OOV.B_with_oov_month_emb.rmsle, 4), n(AB_OOV.B_with_oov_month_emb.r2_log, 4), n(AB_OOV.B_with_oov_month_emb.mae, 2), pct(AB_OOV.B_with_oov_month_emb.wape_pct), pct(AB_OOV.B_with_oov_month_emb.smape_pct)],
      ["Diagnostik 3: `PyTorch MLP` B tanpa `emb_mo`", `**${n(AB_OOV.B_fixed_cyclical_month.rmsle, 4)}**`, `**${n(AB_OOV.B_fixed_cyclical_month.r2_log, 4)}**`, `**${n(AB_OOV.B_fixed_cyclical_month.mae, 2)}**`, `**${pct(AB_OOV.B_fixed_cyclical_month.wape_pct)}**`, `**${pct(AB_OOV.B_fixed_cyclical_month.smape_pct)}**`],
    ], { numeric: [1, 2, 3, 4, 5], fontSize: 16 }),
  body(`Ketiga hasil kontrol pada ${tref(0)} menegaskan validitas rancangan. Pertama, melatih pada \`log1p(ridership)\` memangkas *Test RMSLE* sebesar ${pct(logDropPct, 1)}, dari ${n(AB_TT.train_on_raw_ridership.rmsle, 4)} menjadi ${n(AB_TT.train_on_log_ridership.rmsle, 4)}, sekaligus menurunkan SMAPE sebesar ${n(AB_TT.train_on_raw_ridership.smape_pct - AB_TT.train_on_log_ridership.smape_pct, 2)} poin persentase dengan selisih WAPE agregat hanya 0,17 poin persentase; pelatihan pada skala mentah mengorbankan akurasi relatif ratusan stasiun kecil demi mengejar gradien beberapa stasiun hub besar. Kedua, penambahan satu kolom \`is_us_holiday\` memangkas *Test RMSLE* khusus hari libur sebesar ${pct(holDropPct, 1)}, menurunkan WAPE hari libur sebesar ${n(wapeHolDiff, 2)} poin persentase dari ${pct(AB_HOL.holidays_only_without_feature.wape_pct)} menjadi ${pct(AB_HOL.holidays_only_with_feature.wape_pct)}, serta menaikkan koefisien determinasi skala penumpang asli §R^2_{\\text{raw}}§ lebih dari tiga kali lipat dari ${n(AB_HOL.holidays_only_without_feature.r2_raw, 4)} menjadi ${n(AB_HOL.holidays_only_with_feature.r2_raw, 4)}. Ketiga, penghapusan *embedding* diskrit bulan yang bersifat OOV memperbaiki *Test RMSLE* \`PyTorch MLP\` Skenario A dari ${n(AB_OOV.A_with_oov_month_emb.rmsle, 4)} menjadi ${n(AB_OOV.A_fixed_cyclical_month.rmsle, 4)} dan memangkas *Test WAPE* Skenario B dari ${pct(AB_OOV.B_with_oov_month_emb.wape_pct)} menjadi ${pct(AB_OOV.B_fixed_cyclical_month.wape_pct)} karena vektor bulan 10—12 tidak lagi berisi bobot acak tak terlatih.`),

  sub("3.7", "Interpretabilitas Model dengan Nilai TreeSHAP"),
  body(`Untuk memastikan model tidak bekerja sebagai kotak hitam, dihitung kontribusi fitur exact TreeSHAP bawaan \`LightGBM\` ${cite("treeshap")} pada 10.000 sampel acak data *Test* untuk kedua skenario, seperti terlihat pada ${fref()}.`),
  ...figure("fig_03_shap_importance.png", "Sepuluh Fitur Teratas Menurut Mean |SHAP| pada *LightGBM* Skenario A dan Skenario B", "Grafik batang horizontal TreeSHAP Skenario A vs B", { widthIn: 5.5 }),
  body(`Pergeseran struktur fitur antara kedua skenario tampak jelas pada ${fref(0)}. Pada Skenario A, prediksi didominasi oleh identitas kompleks stasiun \`station_complex_id\` dengan rata-rata nilai mutlak SHAP sebesar ${n(SHAP_A.station_complex_id, 3)} dan jam harian \`hour\` sebesar ${n(SHAP_A.hour, 3)}, lalu diikuti komponen siklikal \`hour_cos\` serta hari dalam pekan \`day_of_week\`. Fitur spasial kasar seperti \`borough\`, \`latitude\`, dan \`longitude\` hanya menyumbang ${n(SHAP_A.longitude, 3)}—${n(SHAP_A.borough, 3)} karena identitas unik stasiun sudah memotret skala setiap lokasi jauh lebih presisi.`),
  body(`Sebaliknya pada Skenario B, keempat fitur historis langsung menempati empat besar, dipimpin \`roll_4w_same_dow_hour\` sebesar ${n(SHAP_B.roll_4w_same_dow_hour, 3)} lalu diikuti \`lag_168h\`, \`lag_24h\`, dan \`roll_7d_same_hour\`. Karena keempatnya sudah membawa pola dasar masing-masing stasiun dan jamnya, kontribusi langsung \`station_complex_id\` dan \`hour\` menyusut drastis hingga di bawah 0,015. Sementara itu, \`day_of_week\` sebesar ${n(SHAP_B.day_of_week, 3)} dan \`is_us_holiday\` sebesar ${n(SHAP_B.is_us_holiday, 3)} tetap berperan penting sebagai pengoreksi saat jenis hari target berbeda dari hari kemarin.`),

  sub("3.8", "Analisis Galat Mendalam pada Data Uji Tahanan"),
  body(`Agar analisis galat bebas dari bias seleksi *post-hoc*, model yang dibedah pada bagian ini adalah pemenang berdasarkan *Validation RMSLE* di tiap skenario, yaitu \`XGBoost\` untuk Skenario A dan \`LightGBM\` untuk Skenario B. Sebaran nilai aktual terhadap prediksi serta distribusi residual logaritmik pada ${fref()} memperlihatkan bahwa prediksi mengikuti garis identitas sepanjang rentang 0—10, dengan residual simetris berpusat sangat dekat ke nol pada rata-rata +0,028 dan simpangan baku 0,314.`),
  ...figure("fig_04_actual_vs_pred_residuals.png", "Sebaran Nilai Aktual terhadap Prediksi dan Distribusi Residual Logaritmik (*LightGBM* Skenario B)", "Scatter aktual vs prediksi dan histogram residual logaritmik", { widthIn: 5.5 }),
  body(`Profil galat menurut jam dan deret total penumpang harian sepanjang 40 hari *Test* disajikan pada ${fref()}, diikuti rincian menurut kategori hari dan *borough* pada ${fref(2)} serta ${tref()}.`),
  ...figure("fig_05_error_by_hour_and_daily_test.png", "Profil *Test WAPE* menurut Jam Harian dan Deret Total Penumpang Harian (Nov—10 Des 2026)", "Grafik WAPE per jam dan deret waktu harian periode Test", { widthIn: 5.5 }),
  ...figure("fig_06_error_by_daycat_borough.png", "Perbandingan *Test WAPE* menurut Kategori Hari dan *Borough*", "Diagram batang WAPE per kategori hari dan borough", { widthIn: 5.5 }),
  ...table("Ringkasan Galat Data Uji menurut Kategori Hari, *Borough*, dan Tingkat *Hub*", [2400, 1050, 950, 1150, 1150, 1150, 1176],
    ["Segmen Uji", "Baris", "Rerata Aktual", "RMSLE (A)", "WAPE (A)", "RMSLE (B)", "WAPE (B)"], [
      ["Hari kerja reguler", n(EA.by_day_category["Regular Weekday"].rows), n(EA.by_day_category["Regular Weekday"].mean_actual, 1), n(EA.by_day_category["Regular Weekday"].A.rmsle, 4), pct(EA.by_day_category["Regular Weekday"].A.wape_pct), n(EA.by_day_category["Regular Weekday"].B.rmsle, 4), pct(EA.by_day_category["Regular Weekday"].B.wape_pct)],
      ["Akhir pekan", n(EA.by_day_category["Weekend"].rows), n(EA.by_day_category["Weekend"].mean_actual, 1), n(EA.by_day_category["Weekend"].A.rmsle, 4), pct(EA.by_day_category["Weekend"].A.wape_pct), n(EA.by_day_category["Weekend"].B.rmsle, 4), pct(EA.by_day_category["Weekend"].B.wape_pct)],
      ["Hari libur federal AS", n(EA.by_day_category["US Federal Holiday"].rows), n(EA.by_day_category["US Federal Holiday"].mean_actual, 1), n(EA.by_day_category["US Federal Holiday"].A.rmsle, 4), pct(EA.by_day_category["US Federal Holiday"].A.wape_pct), n(EA.by_day_category["US Federal Holiday"].B.rmsle, 4), pct(EA.by_day_category["US Federal Holiday"].B.wape_pct)],
      ["Manhattan", n(EA.by_borough.Manhattan.rows), n(EA.by_borough.Manhattan.mean_actual, 1), n(EA.by_borough.Manhattan.A.rmsle, 4), pct(EA.by_borough.Manhattan.A.wape_pct), n(EA.by_borough.Manhattan.B.rmsle, 4), pct(EA.by_borough.Manhattan.B.wape_pct)],
      ["Brooklyn", n(EA.by_borough.Brooklyn.rows), n(EA.by_borough.Brooklyn.mean_actual, 1), n(EA.by_borough.Brooklyn.A.rmsle, 4), pct(EA.by_borough.Brooklyn.A.wape_pct), n(EA.by_borough.Brooklyn.B.rmsle, 4), pct(EA.by_borough.Brooklyn.B.wape_pct)],
      ["Queens", n(EA.by_borough.Queens.rows), n(EA.by_borough.Queens.mean_actual, 1), n(EA.by_borough.Queens.A.rmsle, 4), pct(EA.by_borough.Queens.A.wape_pct), n(EA.by_borough.Queens.B.rmsle, 4), pct(EA.by_borough.Queens.B.wape_pct)],
      ["Bronx", n(EA.by_borough.Bronx.rows), n(EA.by_borough.Bronx.mean_actual, 1), n(EA.by_borough.Bronx.A.rmsle, 4), pct(EA.by_borough.Bronx.A.wape_pct), n(EA.by_borough.Bronx.B.rmsle, 4), pct(EA.by_borough.Bronx.B.wape_pct)],
      ["Staten Island", n(EA.by_borough["Staten Island"].rows), n(EA.by_borough["Staten Island"].mean_actual, 1), n(EA.by_borough["Staten Island"].A.rmsle, 4), pct(EA.by_borough["Staten Island"].A.wape_pct), n(EA.by_borough["Staten Island"].B.rmsle, 4), pct(EA.by_borough["Staten Island"].B.wape_pct)],
      ["*Top 10 Hubs*", n(EA.by_hub_tier["Top 10 Hubs"].rows), n(EA.by_hub_tier["Top 10 Hubs"].mean_actual, 1), n(EA.by_hub_tier["Top 10 Hubs"].A.rmsle, 4), pct(EA.by_hub_tier["Top 10 Hubs"].A.wape_pct), n(EA.by_hub_tier["Top 10 Hubs"].B.rmsle, 4), pct(EA.by_hub_tier["Top 10 Hubs"].B.wape_pct)],
      ["418 kompleks lainnya", n(EA.by_hub_tier["Other 418 Complexes"].rows), n(EA.by_hub_tier["Other 418 Complexes"].mean_actual, 1), n(EA.by_hub_tier["Other 418 Complexes"].A.rmsle, 4), pct(EA.by_hub_tier["Other 418 Complexes"].A.wape_pct), n(EA.by_hub_tier["Other 418 Complexes"].B.rmsle, 4), pct(EA.by_hub_tier["Other 418 Complexes"].B.wape_pct)],
    ], { numeric: [1, 2, 3, 4, 5, 6], fontSize: 16 }),
  body(`Pada hari kerja reguler yang mencakup 68% seluruh baris uji, model Skenario B mencatat kinerja sangat presisi dengan RMSLE ${n(EA.by_day_category["Regular Weekday"].B.rmsle, 4)}, §R^2_{\\log}§ ${n(EA.by_day_category["Regular Weekday"].B.r2_log, 4)}, dan WAPE ${pct(EA.by_day_category["Regular Weekday"].B.wape_pct)}. Pada hari kerja normal di luar pekan Thanksgiving seperti 10 November dan 8—9 Desember, WAPE harian bahkan turun hingga kisaran 7,67%—7,93%. Berdasarkan jam, galat terendah berada pada jam komuter pukul 05.00—15.00 dengan WAPE ${pct(EA.by_hour["6"].wape_B)}—${pct(EA.by_hour["8"].wape_B)}, sedangkan puncak WAPE sebesar ${pct(EA.by_hour["0"].wape_B)}—${pct(EA.by_hour["2"].wape_B)} muncul pada dini hari pukul 00.00—03.00 ketika volume rata-rata hanya 20—82 penumpang per stasiun. Di seluruh lima *borough*, Skenario B memperbaiki galat secara konsisten dengan WAPE terendah pada Queens sebesar ${pct(EA.by_borough.Queens.B.wape_pct)} dan Bronx sebesar ${pct(EA.by_borough.Bronx.B.wape_pct)}.`),
  body(`Sumber galat terbesar pada seluruh periode uji terungkap secara jelas lewat penelusuran delapan hari *Test* terberat pada ${tref()}.`),
  ...table("Delapan Hari Data Uji dengan *WAPE* Skenario B Tertinggi", [1450, 1250, 1250, 1000, 1000, 3076],
    ["Tanggal", "Aktual", "Pred. B", "WAPE A", "WAPE B", "Keterangan Peristiwa Kalender"],
    EA.worst_test_days.map((d) => [
      dateId(d.date), n(d.actual_sum), n(d.pred_B_sum), pct(d.wape_A), pct(d.wape_B), DAY_NOTES[d.date] || "-",
    ]), { numeric: [1, 2, 3, 4], fontSize: 16 }),
  body(`Penelusuran ${tref(0)} mengungkap empat dinamika dunia nyata yang menjadi sumber utama galat tersisa.`),
  ...numbered([
    "Heterogenitas hari libur muncul karena satu kolom biner `is_us_holiday` menyatukan *Thanksgiving Day* dan *Veterans Day*, padahal pola penumpangnya bertolak belakang. Pada *Thanksgiving Day* yang tutup hampir total, penumpang turun menjadi 1,28 juta orang, sedangkan pada *Veterans Day* sebagian besar pekerja swasta tetap berangkat sehingga volume mencapai 4,02 juta orang. Model akhirnya mengambil nilai tengah di kisaran 2,8—3,4 juta penumpang, sehingga meleset terlalu tinggi pada *Thanksgiving* dengan WAPE 152,71% dan terlalu rendah pada *Veterans Day* dengan WAPE 19,49%.",
    "Hari jembatan *Black Friday* pada 27 November bukan hari libur federal, namun volume aktualnya merosot menjadi 2,81 juta penumpang. Model Skenario A memprediksinya seperti hari Jumat biasa di angka 4,00 juta dengan WAPE 49,36%, sedangkan Skenario B tertolong oleh `lag_24h` dari *Thanksgiving* sehingga memangkas WAPE hampir separuh menjadi 28,99%.",
    "Efek gema *lag* (*lag echo*) terjadi pada 3 Desember, tepat tujuh hari pasca-*Thanksgiving*, ketika volume aktual sudah pulih ke 4,67 juta penumpang. Karena fitur `lag_168h` membaca hari *Thanksgiving* sepekan sebelumnya, prediksi Skenario B sempat tertarik turun ke 4,17 juta dengan WAPE 17,63%, lebih tinggi daripada Skenario A yang mencatat 11,61%, sebelum kembali pulih ke kisaran 7,90%—7,93% pada pekan berikutnya.",
    "Acara besar kota memicu lonjakan yang tidak tercatat pada kalender hari libur federal. Pada Minggu 1 November, arus peserta dan penonton *NYC Marathon* mendorong volume aktual naik menjadi 3,02 juta penumpang, jauh di atas hari Minggu biasa yang berada di kisaran 2,2—2,3 juta penumpang.",
  ]),

  bab("IV", "PENUTUP"),
  sub("4.1", "Kesimpulan"),
  body("Berdasarkan seluruh rangkaian eksperimen pada 3.465.858 observasi jam-stasiun tahun 2026 di Google Colab GPU Tesla T4, keempat rumusan masalah dapat dijawab sebagai berikut."),
  ...numbered([
    `Model non-linear berbasis pohon, yakni \`XGBoost\` dan \`LightGBM\`, jauh mengungguli regresi linear \`Ridge\` pada Skenario A maupun kedua *baseline* tanpa pelatihan. Pada Skenario B, \`XGBoost\` mencatat kinerja terbaik di seluruh tujuh metrik uji dengan *Test RMSLE* ${n(SB.XGBoost.test.rmsle, 4)}, §R^2_{\\log}§ ${n(SB.XGBoost.test.r2_log, 4)}, MAE ${n(SB.XGBoost.test.mae, 2)}, dan WAPE ${pct(SB.XGBoost.test.wape_pct)}, sekaligus memangkas galat *Seasonal Naive 168h* sebesar ${pct(rmsleDropNaivePct, 1)}.`,
    `Penambahan fitur historis kausal pada Skenario B menurunkan galat secara konsisten di seluruh keluarga model. *Test RMSLE* \`XGBoost\` turun dari ${n(SA.XGBoost.test.rmsle, 4)} menjadi ${n(SB.XGBoost.test.rmsle, 4)} dengan penurunan WAPE dari ${pct(SA.XGBoost.test.wape_pct)} ke ${pct(SB.XGBoost.test.wape_pct)}, \`LightGBM\` membaik dari ${n(SA.LightGBM.test.rmsle, 4)} menjadi ${n(SB.LightGBM.test.rmsle, 4)}, dan \`Ridge\` memangkas galat sebesar ${pct(ridgeDropPct, 1)} dari ${n(SA.Ridge.test.rmsle, 4)} menjadi ${n(SB.Ridge.test.rmsle, 4)}.`,
    `Ketiga keputusan desain utama terbukti sahih melalui eksperimen ablasi. Target \`log1p(ridership)\` menurunkan *Test RMSLE* sebesar ${pct(logDropPct, 1)} tanpa mengorbankan WAPE agregat secara berarti, fitur \`is_us_holiday\` memangkas WAPE hari libur sebesar ${n(wapeHolDiff, 2)} poin persentase dan menaikkan §R^2_{\\text{raw}}§ lebih dari tiga kali lipat, serta penghapusan *embedding* bulan diskrit memperbaiki *Test WAPE* \`PyTorch MLP\` Skenario B dari ${pct(AB_OOV.B_with_oov_month_emb.wape_pct)} menjadi ${pct(AB_OOV.B_fixed_cyclical_month.wape_pct)}.`,
    `Nilai exact TreeSHAP membuktikan pergeseran penentu utama dari \`station_complex_id\` dan \`hour\` di Skenario A ke empat fitur historis di Skenario B yang dipimpin \`roll_4w_same_dow_hour\` dan \`lag_168h\`. Galat tersisa terbesar tidak bersumber dari hari kerja reguler yang WAPE-nya hanya ${pct(EA.by_day_category["Regular Weekday"].B.wape_pct)}, melainkan dari heterogenitas hari libur, hari jembatan *Black Friday*, acara besar kota seperti *NYC Marathon*, serta efek gema \`lag_168h\` sepekan setelah hari libur besar.`,
  ]),

  sub("4.2", "Saran dan Rekomendasi Implementasi"),
  body(`Untuk penerapan operasional jangka pendek 1—24 jam ke depan, \`XGBoost\` Skenario B direkomendasikan sebagai model utama karena menggabungkan akurasi uji tertinggi pada seluruh metrik dengan waktu latih hanya ${n(SB.XGBoost.train_time_sec, 2)} detik dan inferensi ${n(SB.XGBoost.infer_time_sec, 3)} detik di GPU Tesla T4. Untuk perencanaan kapasitas beberapa pekan ke depan tanpa data *lag* terbaru, \`XGBoost\` Skenario A dengan WAPE ${pct(SA.XGBoost.test.wape_pct)} atau \`LightGBM\` Skenario A dengan RMSLE ${n(SA.LightGBM.test.rmsle, 4)} menjadi pilihan terbaik. Sementara itu, \`Ridge\` Skenario B dengan WAPE ${pct(SB.Ridge.test.wape_pct)} dan waktu inferensi ${n(SB.Ridge.infer_time_sec, 3)} detik di CPU layak dipertimbangkan pada sistem berlatensi ultra-rendah tanpa GPU.`),
  body("Peningkatan akurasi paling berdampak pada tahap pengembangan selanjutnya bukan berasal dari arsitektur yang lebih rumit, melainkan pengayaan fitur eksternal yang langsung menjawab sumber galat pada subbab 3.8. Fitur prioritas mencakup pemisahan kategori hari libur penutupan penuh seperti *Thanksgiving* dan Natal dari hari libur parsial seperti *Veterans Day*, penandaan hari jembatan seperti *Black Friday*, integrasi kalender acara besar kota seperti *NYC Marathon* dan konser stadion, data cuaca per jam, serta indikator apakah `lag_168h` jatuh pada hari libur besar guna meredam efek gema sepekan setelahnya."),
];

const reference = (no, text) => new Paragraph({
  children: [new TextRun({ text: `[${no}]` }), new TextRun({ children: [new Tab()] }), ...runs(text)],
  alignment: AlignmentType.LEFT, tabStops: [{ type: TabStopType.LEFT, position: 567 }],
  indent: { left: 567, hanging: 567 }, spacing: { after: 100, line: 276 },
});
const uncited = Object.keys(SOURCES).filter((k) => !cited.includes(k));
if (uncited.length) throw new Error(`sources never cited: ${uncited.join(", ")}`);
content.push(unnumbered("DAFTAR PUSTAKA"), ...cited.map((k, i) => reference(i + 1, SOURCES[k])));

// ---------- Front Matter: Daftar Istilah ----------
const glossaryAnchorId = "_Toc000";
toc.unshift({ level: 0, text: "DAFTAR ISTILAH", search: "DAFTAR ISTILAH", front: true, anchor: glossaryAnchorId });

function glossaryTable(rawWidths, header, rows, { fontSize = 17, padY = 42 } = {}) {
  const widths = fit(rawWidths);
  const trs = [new TableRow({
    tableHeader: true, cantSplit: true,
    children: header.map((h, i) => cell(h, widths[i], { header: true, keepNext: true, fontSize, padY: 48 })),
  })];
  rows.forEach((row) => {
    trs.push(new TableRow({
      cantSplit: true,
      children: row.map((c, i) => cell(c, widths[i], { fontSize, padY })),
    }));
  });
  return [
    new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths, rows: trs }),
  ];
}

const glossaryPage = [
  new Paragraph({
    alignment: AlignmentType.CENTER, pageBreakBefore: true, spacing: { after: 280 },
    children: [new Bookmark({ id: glossaryAnchorId, children: [new TextRun({ text: "DAFTAR ISTILAH", bold: true, size: 28 })] })],
  }),
  ...glossaryTable([2350, 6676], ["Istilah", "Penjelasan dalam Konteks Laporan"], [
    ["Ablasi (*Ablation Study*)", "Eksperimen kontrol dengan melepas atau mengganti satu keputusan desain untuk membuktikan dampaknya secara empiris terhadap galat."],
    ["*Baseline*", "Model acuan sederhana tanpa pelatihan (*Station-Hour Median* dan *Seasonal Naive*) sebagai tolok ukur minimal kinerja pembelajaran mesin."],
    ["*Borough*", "Lima wilayah administratif *New York City* yang terdiri atas Manhattan, Brooklyn, Queens, Bronx, dan Staten Island."],
    ["*Chronological Split*", "Pemisahan data *Train*, *Validation*, dan *Test* secara berurutan menurut waktu agar tidak terjadi kebocoran informasi masa depan."],
    ["*Early Stopping*", "Penghentian pelatihan iteratif secara otomatis saat galat partisi *Validation* berhenti membaik untuk mencegah *overfitting*."],
    ["*Entity Embeddings*", "Pemetaan variabel kategorikal berkardinalitas tinggi (seperti 428 kompleks stasiun) ke vektor kontinu berdimensi rendah yang dipelajari jaringan saraf."],
    ["*Hyperparameter Tuning*", "Penyetelan parameter rancangan model (seperti kedalaman pohon atau laju belajar) berdasarkan galat pada partisi *Validation*."],
    ["*Lag* (Jeda Historis)", "Nilai penumpang pada jam dan stasiun yang sama di masa lalu (24 jam atau 168 jam sebelumnya) yang digunakan sebagai fitur prediktor kausal."],
    ["*Lag Echo* (Efek Gema)", "Bias prediksi sementara tujuh hari setelah hari libur besar akibat fitur `lag_168h` membaca volume rendah pada hari libur tersebut."],
    ["*One-Hot Encoding*", "Pengodean variabel kategorikal menjadi kolom indikator biner terpisah agar dapat diproses model linear seperti regresi *Ridge*."],
    ["*Out-of-Vocabulary*", "Nilai kategori pada data uji yang tidak pernah muncul selama pelatihan (misalnya bulan Oktober—Desember pada data latih Januari—September)."],
    ["*Overfitting*", "Kondisi model terlalu menyesuaikan pola data latih sehingga galat meningkat saat diuji pada data masa depan."],
    ["*Skewness*", "Ukuran ketidaksimetrisan sebaran data; nilai positif tinggi menandakan ekor kanan panjang yang distabilkan dengan transformasi `log1p`."],
    ["*Target Leakage*", "Kebocoran informasi variabel target ke fitur prediktor (seperti kolom `transfers` yang merupakan bagian dari `ridership`)."],
    ["*Warmup*", "Periode tujuh hari pertama (1—7 Januari 2026) yang dipakai mengisi `lag_168h` awal lalu dibuang seragam dari seluruh skenario."],
  ], { fontSize: 17, padY: 42 }),
];

// ---------- Table of contents ----------
fs.mkdirSync(AUX_DIR, { recursive: true });
fs.writeFileSync(path.join(AUX_DIR, "toc_entries.json"), JSON.stringify(toc, null, 2));
fs.writeFileSync(path.join(AUX_DIR, "table_checks.json"), JSON.stringify(tableChecks, null, 2));
const tocPage = [
  new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 360 },
    children: [new TextRun({ text: "DAFTAR ISI", bold: true, size: 28 })],
  }),
  ...toc.map((e) => new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_W, leader: LeaderType.DOT }],
    indent: { left: [0, 567, 1134][e.level] },
    spacing: { before: e.level ? 0 : 120, after: 40, line: 276 },
    children: [new InternalHyperlink({
      anchor: e.anchor,
      children: [
        ...runs(e.text, { bold: e.level === 0 || undefined }),
        new TextRun({ children: [new Tab(), TOC_PAGES[e.text] || "0"], bold: e.level === 0 || undefined }),
      ],
    })],
  })),
  ...glossaryPage,
];

const pageFooter = () => new Footer({
  children: [new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ children: [PageNumber.CURRENT], size: 22 })],
  })],
});

const doc = new Document({
  creator: "Kelompok Data Sains dan Analisis",
  title: "Pemodelan Prediktif Penumpang Subway New York City per Jam, Tahun 2026",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    characterStyles: [
      { id: "Hyperlink", name: "Hyperlink", run: { color: "000000", underline: { type: UnderlineType.NONE } } },
    ],
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "000000" },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 480, line: LINE }, keepNext: true, outlineLevel: 0 },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "000000" },
        paragraph: { spacing: { before: 240, after: 120, line: LINE }, keepNext: true, outlineLevel: 1 },
      },
      {
        id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, italics: false, color: "000000" },
        paragraph: { spacing: { before: 180, after: 100, line: LINE }, keepNext: true, outlineLevel: 2 },
      },
    ],
  },
  numbering: {
    config: [{
      reference: "numbers",
      levels: [{
        level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } },
      }],
    }],
  },
  sections: [
    { properties: { page: { size: PAGE, margin: MARGIN } }, children: cover },
    {
      properties: { type: SectionType.NEXT_PAGE, page: { size: PAGE, margin: MARGIN, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } } },
      footers: { default: pageFooter() }, children: tocPage,
    },
    {
      properties: { type: SectionType.NEXT_PAGE, page: { size: PAGE, margin: MARGIN, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } } },
      footers: { default: pageFooter() }, children: content.flat(),
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log(`wrote ${OUT} (${buf.length} bytes)`);
});
