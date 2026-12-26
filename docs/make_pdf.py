from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

OUT = str(Path(__file__).with_name("Application_Walkthrough_and_Viva_Guide.pdf"))
ss = getSampleStyleSheet()
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14.5, spaceAfter=5)
S = ParagraphStyle("s", parent=B, fontSize=8.8, leading=12, spaceAfter=0)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=17, textColor=colors.HexColor("#1b4965"), spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1b4965"), spaceBefore=10, spaceAfter=4, keepWithNext=1)
H3 = ParagraphStyle("h3", parent=ss["Heading3"], fontSize=10.5, textColor=colors.HexColor("#c4472b"), spaceBefore=6, spaceAfter=2)
Q = ParagraphStyle("q", parent=B, leftIndent=12, backColor=colors.HexColor("#eef5f9"), borderPadding=5, spaceBefore=3, spaceAfter=7)
BUL = ParagraphStyle("bul", parent=B, leftIndent=14, bulletIndent=3, spaceAfter=2)
TITLE = ParagraphStyle("t", parent=ss["Title"], fontSize=24, textColor=colors.HexColor("#1b4965"), leading=29)

def P(t, st=B): return Paragraph(t, st)
def bl(items): return [Paragraph(i, BUL, bulletText="\u2022") for i in items]
def tbl(rows, widths, head=True):
    data = [[Paragraph(str(c), S) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#b8c4cc")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe9f1"))]
    t.setStyle(TableStyle(st)); return t

f = []
f += [Spacer(1, 3 * cm), P("Fake Account &amp; Bot Network Detection via Graph Structure", TITLE),
      P("Application walkthrough, backend explained step by step, and a viva guide", H2), Spacer(1, .4 * cm),
      P("REVA University - School of CSE - Research Activity 2 (Major Research Project)<br/>"
        "Center: AI &amp; ML | Guide: Dr. Rashmi C | Project review: 14 November"),
      Spacer(1, .6 * cm),
      P("<b>What this document gives you</b>"),
      *bl(["1. Are all three research gaps covered by the app? (honest answer, with limits)",
           "2. The real-data results: how they were tested, what was found, and how far to trust them",
           "3. What happens in the synthetic backend, step by step",
           "4. The tabs: what each one is for, what it represents, what runs behind it",
           "5. How to present it to the invigilator: a 2-minute pitch, a demo script, likely questions with answers, and what NOT to claim",
           "6. A pre-demo checklist"]),
      Spacer(1, .6 * cm),
      P("<i>Section 2 uses real Twitter accounts (Cresci-2015). Sections 3 and 4 quote synthetic-mode numbers from the default setting (seed 7, 450 genuine + 90 bots, "
        "6 bot groups); those illustrate the method and are not real-world accuracy.</i>", S),
      PageBreak()]

# ---------------------------------------------------------------- 1
f += [P("1. Are all the research gaps in the application?", H1),
      P("<b>Short answer: yes, each of the three gaps and all five objectives have a working counterpart in the app.</b> "
        "The app opens on real data (Cresci-2015) and keeps the synthetic network for controlled attacks. TwiBot-20/22 and the classic Sybil algorithms are not included; "
        "both are listed honestly below so you are never caught off guard."),
      tbl([["Gap in the paper", "Objective", "How the app addresses it", "Where to see it"],
           ["<b>Gap 1</b> Structure-only detection is not isolated; no clean comparison with a content baseline",
            "1, 4",
            "All graph models receive only graph/time features. A separate TF-IDF + Logistic Regression model sees only post text, and is never mixed with the graph models. Same split, same test accounts, same metrics.",
            "Tab 4 (Model comparison) in both modes; the 'Structure-only' column is in synthetic mode"],
           ["<b>Gap 2</b> Temporal structure and feature importance under-studied",
            "2, 3, 5",
            "17 features: 12 structural + 5 temporal (the real-data set differs slightly, see section 2). Feature-group ablation re-trains a Random Forest (a) with only one group, (b) with everything except that group, and (c) structural-only vs structural+temporal. Random-Forest importances rank each feature.",
            "Tab 3 (Graph features) and Tab 6 (Feature ablation)"],
           ["<b>Gap 3</b> Robustness to camouflage and AI-generated content rarely tested",
            "4, 5",
            "Models are trained once on the baseline network, then tested on 5 controlled bot-behaviour changes (camouflage, sparse groups, reduced synchronization, changed timing, LLM-style text). Delta-F1 is reported. Live sliders let you create your own attack. On real data: unseen sellers and small batches.",
            "Tab 5 in both modes"]],
          [3.4, 1.9, 7.2, 4.5]),
      Spacer(1, .3 * cm),
      P("Objective-by-objective check", H2),
      tbl([["#", "Objective in the paper", "Status in the app"],
           ["1", "Structure-only graph framework using topology + temporal patterns", "Done: build_graph -> compute_features -> DetectorBank"],
           ["2", "Structural features: degree, clustering, reciprocity, community density, centrality", "Done: all of these are computed (plus triangles, avg-neighbour degree, conductance, PageRank, betweenness, k-core)"],
           ["3", "Temporal features: creation synchronization, bursts, cadence", "Done: creation similarity, burst rate, interaction synchrony, activity entropy, growth rate (real account-creation and tweet dates in real mode; simulated ones in synthetic mode)"],
           ["4", "Compare feature classifiers, classical anomaly detectors and GNNs (GraphSAGE, GAT) with a separate content baseline",
            "Done: Logistic Regression, Random Forest; community-outlier, spectral clustering, Isolation Forest; GraphSAGE; GAT; text baseline"],
           ["5", "Evaluate performance and robustness; rank discriminative features", "Done: P/R/F1/PR-AUC/ROC-AUC, delta-F1, group-level precision/recall, inference time, ablation"]],
          [0.8, 8, 7.7]),
      P("Honest limitations (say these before the examiner finds them)", H2),
      *bl(["<b>The real data is old.</b> Cresci-2015 was collected up to 2013 and its fakes were bought in bulk. TwiBot-20/22 need the authors' permission and are the next step. "
           "Section 2 lists the limits of the real results in full.",
           "<b>The attack scenarios are synthetic.</b> Camouflage and AI-written text are simulated; they have not been tested on real accounts.",
           "<b>Classic Sybil algorithms are not re-implemented.</b> SybilGuard, SybilRank, CatchSync, CopyCatch and Fraudar are in the literature table as related work. "
           "The paper's own methodology names spectral clustering and community-outlier detection as the classical detectors, and those are what is implemented.",
           "<b>Some features are approximated.</b> 'Follow/unfollow burst rate' is measured as the share of an account's events in its busiest day; "
           "'interaction synchrony' is the overlap of active weeks between linked accounts.",
           "<b>The ablation uses a Random Forest only</b>, for speed and clarity.",
           "<b>GNNs train on the whole graph at once</b> (sparse links, no PyTorch Geometric). This handled 1.9 million real links; TwiBot-22 scale needs mini-batch training.",
           "<b>Group-level metrics</b> (synthetic mode) are computed over all accounts; per-account metrics use only the held-out test split."]),
      PageBreak()]

# ---------------------------------------------------------------- 2 real data
f += [P("2. Real-data results (Cresci-2015)", H1),
      P("The data", H2),
      P("Cresci-2015 (IIT-CNR, Italy) holds real Twitter accounts whose labels are known: two groups of verified humans, and fakes that the researchers bought from three sellers."),
      tbl([["Group", "Type", "Accounts", "Tweets"],
           ["TFP", "Human", "469", "563,693"], ["E13", "Human", "1,481", "2,068,037"],
           ["FSF", "Fake", "1,169", "22,910"], ["INT", "Fake", "1,337", "58,925"], ["TWT", "Fake", "845", "114,192"],
           ["<b>Total</b>", "", "<b>5,301</b> (3,351 fake)", "2,827,757"]], [3, 3, 5, 4]),
      P("How accounts are connected", H2),
      P("There are 4.25 million follow links, but only 7,108 join two labelled accounts. So we build a <b>shared-target network</b>: each account is linked to the (up to 10) accounts whose follow lists "
        "are most similar to its own. Rarely followed targets count more (TF-IDF cosine similarity). Labels are never used in this step. "
        "The GNNs additionally pass messages along the real follow links, including 51,603 outside accounts followed by at least 5 labelled ones. Outside accounts are never scored."),
      P("The real-data features are again 12 structural + 5 temporal. Four new ones describe shared targets (share of shared targets, target popularity, closest and top-10 similarity). "
        "Four follower-based ones are removed (see the next heading). Follow links have no dates, so timing comes from account creation and tweets."),
      P("The data fault we found", H2),
      P("Before training we tested every feature alone. <b>Reciprocity</b> separated the two <i>human</i> groups from each other with ROC-AUC 0.986, which should not happen. The likely cause: for 84% of the E13 accounts checked, the follower file "
        "implies more mutual follows than the profile has followers. It appears to include accounts the user <i>follows</i>. A model could have scored well just by recognising this fault. "
        "We removed in_degree, follow_ratio, reciprocity and pagerank, and retrained the GNNs without any follower links. The highest human-vs-human score fell to 0.640."),
      P("How it was tested", H2),
      *bl(["<b>Unseen seller (headline):</b> one seller is removed from training and validation. The test is all of that seller's accounts plus 390 held-out humans.",
           "<b>Small batch:</b> the same, but only 10 of that seller's accounts are left in the data and the graph is rebuilt. 10 draws per seller, so 100 different fakes each.",
           "<b>Random split:</b> 60/20/20. The easiest test, because the test fakes come from batches seen in training.",
           "<b>Rules fixed in advance:</b> thresholds use validation accounts only. GAT would be the main model only if, without follower links, it matched Random Forest on every unseen seller and in the small-batch test. It did."]),
      P("Results: % of fakes caught", H2),
      tbl([["Detector", "FSF", "INT", "TWT", "Humans flagged (highest)", "10 only: FSF", "10 only: INT", "10 only: TWT"],
           ["<b>GAT (main)</b>", "100", "99.4", "<b>98.0</b>", "0%", "100", "100", "<b>95</b>"],
           ["Random Forest", "100", "99.0", "96.1", "0.3%", "100", "<b>0</b>", "51"],
           ["GraphSAGE", "100", "99.4", "77.4", "0%", "100", "100", "99"],
           ["Text-only baseline", "100", "99.3", "57.3", "4.6%", "100", "100", "58"],
           ["Logistic Regression", "99.2", "99.0", "18.3", "1.0%", "100", "13", "61"],
           ["Community outlier", "99.3", "99.9", "0.0", "11.5%", "100", "100", "100"],
           ["Spectral clustering", "66.2", "98.6", "8.5", "59.9%", "100", "100", "100"],
           ["Isolation Forest", "0.9", "100", "0.0", "85.1%", "100", "100", "7"]],
          [3.6, 1.5, 1.5, 1.5, 3.0, 1.9, 1.9, 2.1]),
      P("'Humans flagged' is the highest rate across both tests. The 95% range for GAT on TWT is 97.0-98.9%.", S),
      P("<b>The story:</b> TWT behaves differently from the other two sellers, and that is where models separate. Random Forest looks almost as good as GAT until the batch is small; then it still ranks the INT fakes above "
        "nearly all humans, but below its cut-off, so it catches none."),
      P("How far to trust these numbers", H2),
      *bl(["<b>Old data.</b> Collected up to 2013; today's bots are untested.",
           "<b>Bulk-bought fakes.</b> Even 10 accounts from one seller can form a visible cluster. A fake acting alone is untested.",
           "<b>Unseen sellers are still in the network.</b> They have no labels in training, but their accounts are present, so the group pattern is visible.",
           "<b>The same two human groups</b> appear in training and testing. Other kinds of people may be flagged more often.",
           "<b>Limited sample.</b> 0 false alarms among 390 humans is consistent with a true rate of up to about 1%.",
           "<b>One training run per test.</b> The 95% ranges do not include variation between runs."]),
      PageBreak()]

# ---------------------------------------------------------------- 3 backend
f += [P("3. What happens in the synthetic backend, step by step", H1),
      P("The code lives in <b>botlab/core.py</b> (the research pipeline), <b>botlab/real_data.py</b> and <b>botlab/train.py</b> (real data and its training), and <b>app.py</b> (the Streamlit interface). "
        "Real mode loads models that are already trained. In <b>synthetic mode</b> the chain below runs once and is then cached, so clicking around is instant."),
      tbl([["Step", "Function", "What it does (one line)"],
           ["0", "Sidebar -> Params", "Your sliders are packed into an immutable settings object; it is the cache key"],
           ["1", "build_graph", "Creates the synthetic social network: genuine users, planted bot groups, timestamps, post text"],
           ["2", "compute_features", "Turns every account into 17 numbers using graph structure and timing"],
           ["3", "DetectorBank.__init__", "Splits accounts 60/20/20, scales features, trains 8 detectors, tunes thresholds"],
           ["4", "score_all / evaluate", "Each detector gives every account a bot-score; metrics are computed on the test accounts"],
           ["5", "robustness", "Rebuilds the network with changed bot behaviour and tests the already-trained models"],
           ["6", "ablation", "Re-trains Random Forests with feature groups removed to find what matters"]],
          [1.2, 4.5, 11.3]),
      P("Step 0 - Parameters and caching", H2),
      P("The sliders (genuine accounts, bots, group size, seed) create a frozen <font face='Courier'>Params</font> object. Streamlit's <font face='Courier'>cache_resource</font> "
        "uses it as the key: same settings = reuse the trained world; change a slider = rebuild. The seed makes the whole experiment repeatable, which matters for a research demo."),
      P("Step 1 - Building the synthetic network (<font face='Courier'>build_graph</font>)", H2),
      P("<b>Genuine users (450).</b> Each belongs to one of 6 interest communities (sports, music, tech, food, travel, news). Each follows about 10 accounts, 80% inside its community, "
        "choosing popular accounts more often (preferential attachment). 45% of follows are followed back (high reciprocity, as in real life). "
        "<b>10% are power users</b> who follow many accounts, and <b>12% were created in signup waves</b> (campaign cohorts) - deliberately included so genuine users sometimes look suspicious and the task is not trivial."),
      P("<b>Bots (90, in 6 coordinated groups of 15).</b> Bots in a group follow each other with probability 0.35 (the 'group density'). "
        "Most bots mass-follow ~30+ popular genuine accounts; <b>35% are 'stealth' bots</b> that follow a normal number of accounts and get followed back more often. "
        "Genuine users rarely follow bots back (4%) in the baseline - those few links are the 'attack edges' that Sybil defences assume are rare."),
      P("<b>Timestamps (days 0-1200).</b> Genuine accounts are created at random times and act in irregular, bursty patterns. Bots in one group are created within about 3 days of each other "
        "(batch creation) and act with clock-like, regular gaps (controlled by 'timing noise'). Each follow link carries a timestamp."),
      P("<b>Post text.</b> Generated only for the separate content baseline. Genuine users write about their community's topic. Classic bots write spam words (free, click, giveaway). "
        "In 'LLM mode' bots write exactly like genuine users, so a text detector cannot tell them apart."),
      P("Step 2 - Feature engineering (<font face='Courier'>compute_features</font>)", H2),
      P("Every account becomes a row of 17 numbers. <b>None uses post text.</b>"),
      tbl([["Group", "Feature", "Computed how", "Why it may reveal bots"],
           ["Connectivity", "in_degree, out_degree, follow_ratio", "Counts of incoming/outgoing links; ratio = in/(out+1)", "Bots follow many, are followed by few"],
           ["Local structure", "clustering, triangles, avg_neighbor_degree", "NetworkX on the undirected graph", "Bot groups form tight triangles"],
           ["Relationship", "reciprocity", "Share of an account's follows that are followed back", "Bots are rarely followed back; groups follow each other"],
           ["Community", "community_density, community_conductance", "Louvain community detection; edges inside / possible edges; external links / total links", "Bot groups form dense, isolated clusters"],
           ["Importance", "pagerank, betweenness, k_core", "Standard NetworkX centralities (betweenness sampled with k=120)", "Position and influence in the network"],
           ["Temporal", "creation_similarity", "Average exp(-|date gap|/14 days) over neighbours", "Neighbours created together = batch creation"],
           ["Temporal", "burst_rate", "Share of an account's events falling on its busiest day", "Automation produces bursts"],
           ["Temporal", "interaction_synchrony", "Average overlap (Jaccard) of active weeks with linked accounts", "Coordinated groups act in the same weeks"],
           ["Temporal", "activity_entropy", "Entropy of the histogram of log time-gaps between events", "Low entropy = machine-like regular timing"],
           ["Temporal", "growth_rate", "Connections per day since creation", "Unnaturally fast network growth"]],
          [2.2, 4.2, 6.3, 4.3]),
      P("Step 3 - Split, preprocessing and training (<font face='Courier'>DetectorBank</font>)", H2),
      *bl(["<b>Stratified split 60 / 20 / 20</b> (train / validation / test) so the bot fraction is the same in each. Same split for every model (as the paper requires).",
           "<b>Preprocessing:</b> log(1+x) to tame heavy-tailed counts, then standardization fitted on the training accounts only (no leakage).",
           "<b>Threshold tuning:</b> a model outputs a score; the cut-off for 'bot' is chosen to maximize F1 on the <i>validation</i> set, never on the test set."]),
      tbl([["Model", "Type", "How it decides"],
           ["Logistic Regression", "Supervised, feature-based", "Weighted sum of features (class-balanced)"],
           ["Random Forest", "Supervised, feature-based", "300 decision trees voting; gives feature importances"],
           ["Community outlier", "Unsupervised anomaly", "Score = community density - conductance + creation similarity (z-scored); no labels used to build the score"],
           ["Spectral clustering", "Unsupervised anomaly", "Clusters the adjacency matrix; accounts in unusually dense clusters score high"],
           ["Isolation Forest", "Unsupervised anomaly", "Flags accounts whose feature vectors are easy to isolate (statistical outliers)"],
           ["GraphSAGE", "Graph Neural Network", "Each account's vector is combined with the <i>average of its neighbours'</i> vectors, two layers deep"],
           ["GAT", "Graph Neural Network", "Like GraphSAGE but learns <i>attention weights</i>: which neighbours matter more (4 heads)"],
           ["Content baseline", "Text only (separate)", "TF-IDF of post text + Logistic Regression; never sees the graph"]],
          [3.3, 3.7, 10]),
      P("The two GNNs train for 200 epochs with a class-weighted loss and keep the epoch with the best validation PR-AUC. They receive the 17 graph/time features per account "
        "<i>plus</i> message passing over the follow graph - that is what makes them 'graph' models."),
      P("Step 4 - Evaluation (<font face='Courier'>evaluate</font>, <font face='Courier'>timing</font>)", H2),
      *bl(["<b>Precision</b> = of accounts flagged, how many are really bots. <b>Recall</b> = of real bots, how many were caught. <b>F1</b> balances them. "
           "<b>PR-AUC / ROC-AUC</b> measure ranking quality across all thresholds. Accuracy is deliberately not reported (bots are only ~17%, so 'say everyone is genuine' scores 83%).",
           "<b>Group-level detection:</b> flagged accounts that are connected form clusters. Group precision = share of flagged clusters (3+ accounts) that are mostly bots. "
           "Group recall = share of planted bot groups where at least half the members were flagged.",
           "<b>Inference time:</b> seconds to score all accounts, per model."]),
      P("Step 5 - Robustness testing (<font face='Courier'>robustness</font>)", H2),
      P("This is the paper's central experiment. The trained models are <b>frozen</b>. For each scenario the network is rebuilt with the <b>same seed</b> (same genuine users) but changed bot behaviour, and the frozen models are tested on the <b>same test accounts</b>. "
        "Delta-F1 = F1(original) - F1(perturbed). Smaller drop = more robust."),
      tbl([["Scenario", "What changes in build_graph", "Real-world meaning"],
           ["Camouflage", "camouflage = 0.85: bots follow a normal number of accounts in one community; genuine users follow back ~50%", "Bots befriend genuine users to look normal"],
           ["Sparse groups", "group_density 0.35 -> 0.06", "Bots coordinate loosely, not as a dense block"],
           ["Reduced synchronization", "creation spread 3 -> 250 days", "Bot accounts are created slowly over time"],
           ["Changed timing", "timing_noise 0.15 -> 1.3", "Bots randomize their activity to look human"],
           ["AI-generated text", "bots write like genuine users", "LLM bots; only the text baseline is expected to change"]],
          [3.3, 8, 5.7]),
      P("Observed with the default seed:", H3),
      tbl([["Model", "Baseline F1", "Camouflage", "Sparse groups", "Less sync", "New timing", "AI text"],
           ["Logistic Regression", "1.00", "0.97", "0.88", "0.91", "0.97", "1.00"],
           ["Random Forest", "1.00", "1.00", "0.88", "1.00", "0.94", "1.00"],
           ["GraphSAGE", "1.00", "<b>0.20</b>", "0.88", "0.91", "0.88", "1.00"],
           ["GAT", "0.94", "0.80", "<b>0.11</b>", "<b>0.00</b>", "<b>0.00</b>", "0.94"],
           ["Community outlier (unsup.)", "0.89", "0.29", "0.11", "<b>0.00</b>", "0.89", "0.89"],
           ["Text-only baseline", "0.97", "0.94", "1.00", "0.97", "0.97", "<b>0.00</b>"]],
          [4.4, 2.0, 2.1, 2.3, 2.0, 2.1, 2.1]),
      P("<b>The story:</b> graph methods are completely immune to AI-written text, but are hurt by structural camouflage, sparse groups and desynchronization - "
        "and the text baseline is the mirror image. Neither family is safe everywhere, which is exactly the trade-off the research question asks about. "
        "The GAT collapses (F1 0.00-0.11) under several changes: it learned thresholds tied to the baseline feature distribution, which is itself a finding about GNN brittleness when behaviour drifts."),
      P("Step 6 - Feature ablation (<font face='Courier'>ablation</font>)", H2),
      P("A Random Forest is re-trained several times: with <b>only</b> one feature group, and with <b>everything except</b> that group, plus structural-only vs all features. "
        "Observed: removing the temporal group drops F1 from 1.00 to 0.91, and the temporal group alone reaches 1.00, so temporal features add real value over static structure. "
        "Top-ranked individual features: activity entropy, reciprocity, creation-time similarity, follow ratio, interaction synchrony."),
      PageBreak()]

# ---------------------------------------------------------------- 3 tabs
f += [P("4. The tabs: purpose, meaning, and what runs behind them", H1),
      P("Real-data mode (opens first)", H2),
      P("The sidebar chooses which test is shown: one of the three unseen sellers, or the random split. Accounts appear by number only."),
      tbl([["Tab", "What it shows", "What to point at"],
           ["1 Overview", "GAT's results on the three unseen sellers and its false alarms", "98.0% on TWT, the hardest seller, and the blue caution box"],
           ["2 Network view", "Test accounts, linked when they follow similar targets", "The tight fake clusters; then switch to 'Detector mistakes'"],
           ["3 Graph features", "Each feature for humans vs fakes, with quartiles per group", "topk_similarity: fakes share far more targets"],
           ["4 Model comparison", "All eight detectors with 95% ranges; a button that re-scores every account with the saved models", "Always read fakes caught together with humans flagged"],
           ["5 Robustness", "Unseen sellers side by side with the 10-account test", "Random Forest dropping to 0 for INT while GAT holds"],
           ["6 Feature ablation", "Random Forest with feature groups removed (about 20 s)", "Removing one group changes little: several carry the same signal"],
           ["7 Inspect an account", "One account's scores, thresholds, verdicts and features", "Choose 'GAT mistakes' to discuss a missed fake"],
           ["8 Limitations", "What the results do not prove", "Finish here"]], [3.4, 7.4, 6.2]),
      P("Synthetic mode (ten tabs)", H2),
      P("Tabs 1-7 are the research pipeline. Tabs 8-10 are presentation tabs added for the project review: motivation, "
        "a direct text-vs-structure comparison, and an honest roadmap. They add no new models and change no metrics; "
        "every number they show is read live from results the app has already computed.")]
tabs = [
    ("Tab 1 - Overview", "Sets the story before showing numbers.",
     "The problem in plain words, the methodology diagram (Figure 1 of the paper), and a table that maps each research gap to the tab that answers it. Four headline numbers: network size, best structure-only model, its F1, and the text baseline F1.",
     "No new computation; it reads the already-trained models.",
     "Start here. Say: 'Existing detectors read text; AI bots beat them; we test whether structure and timing alone can detect bots, and how robust that is.'"),
    ("Tab 2 - Network view", "Shows that bot networks are visible in the graph.",
     "The whole network drawn with a force-directed layout. Dots are accounts, lines are follows. Colour by ground truth (green genuine, red bot), by the chosen detector's verdict, or by its mistakes (orange). Side panel shows F1, precision/recall and group detection for the chosen model.",
     "Spring layout of the undirected graph (cached), predictions from score_all thresholded at the validation-tuned cut-off.",
     "Switch between 'Ground truth' and 'Detector verdict' and show they match. Pick a weak model (Isolation Forest) to show mistakes. Hover a dot to see its score and degrees."),
    ("Tab 3 - Graph features", "Shows WHY detection works: the signals themselves.",
     "Pick a feature group and feature, read its definition, and see overlaid histograms for bots vs genuine accounts plus a bar chart of how strongly each feature separates the two classes.",
     "Reads the 17-column feature table; separation = |mean_bot - mean_genuine| / std.",
     "Show a clear one (activity_entropy or follow_ratio), then a weak one, and repeat the paper's caution: 'no single feature is proof of a bot; that is why models combine them.'"),
    ("Tab 4 - Model comparison", "Answers Gap 1: structure-only vs content-based, fairly.",
     "A table of Precision, Recall, F1, PR-AUC, ROC-AUC, group precision/recall, a Structure-only flag, and inference time for all 8 models, plus a bar chart.",
     "evaluate on the held-out test accounts and timing.",
     "Point to the Structure-only column: seven graph models vs one text model, same split. Explain why accuracy is not shown (imbalanced classes)."),
    ("Tab 5 - Robustness lab", "Answers Gap 3: what happens when bots adapt.",
     "Button 'Run all 6 scenarios' produces an F1 heatmap (models x scenarios) and a bar chart of delta-F1. Below, the 'Live attack' sliders (camouflage, group density, creation spread, timing noise, LLM text) let you design your own bot behaviour and see before/after F1 for every model.",
     "robustness: rebuilds the network per scenario, tests frozen models. Live attack: build_graph with your slider values, then evaluate.",
     "The showpiece. Click Run (cache it before the review), read the heatmap row for the text baseline (dies at AI text) and the GraphSAGE row (dies at camouflage). Then drag camouflage up live."),
    ("Tab 6 - Feature ablation", "Answers Gap 2: which signals matter, and do temporal ones help?",
     "Bar chart of F1 with a feature group alone vs everything except that group; a metric showing the effect of removing temporal features; and a ranked list of individual feature importances.",
     "ablation: repeated Random Forest training on feature subsets.",
     "Say: 'Temporal features add measurable value over static structure (F1 1.00 vs 0.91), which fills the gap that Sybil defences use only static graphs.'"),
    ("Tab 7 - Inspect an account", "Makes the result concrete and explainable for one account.",
     "Choose a random bot or genuine account (or by id). See each model's score, threshold and verdict; its one-hop neighbourhood drawn as a mini graph; and its features compared with the median genuine account (ratio column).",
     "Looks up the score of that node from score_all and its row in the feature table.",
     "Great for questions like 'why was this flagged?': show the ratio column - e.g. follows 2x more accounts, reciprocity near zero. Also shows the post text that only the content baseline sees."),
    ("Tab 8 - Why this matters", "Motivates the project in plain language before any technical detail.",
     "Three short panels: the problem (AI-written bots defeat text-based detectors), the impact (scams, election influence, fake engagement) and our approach (structure + timing only). "
     "A three-column 'before vs after' explainer: text-based detection, structure-only detection, and what this project measures. "
     "A live callout with two numbers: the text-only baseline F1 under the LLM-text scenario, and the best structure-only F1 under the same scenario, each with its change from the baseline network. "
     "The reference cited is Yang &amp; Menczer, 2024, 'Anatomy of an AI-powered malicious social botnet'.",
     "No new computation. The callout reads the cached Tab 5 robustness results (same run_rob cache). If they are not computed yet, the tab shows a button that runs them once and then every tab reuses them.",
     "Use it as the opening slide. Read the callout aloud: the text model's F1 falls to the number on screen while the graph model's stays put. Say 'this is why we study structure'."),
    ("Tab 9 - Text vs structure", "Shows side by side that the two families use completely separate inputs and fail in different situations.",
     "A diagram with two separate lanes: post text -> TF-IDF -> Logistic Regression for the content baseline, and links + timestamps -> 17 features -> the best structure-only model. "
     "A grouped bar chart and table comparing the two models' F1 and PR-AUC on (a) the baseline network, (b) the LLM-text scenario and (c) the camouflage scenario, plus the best structure-only model per scenario. "
     "Below, one example test account: its post text with the text model's score and verdict, and its 17 graph features (vs the genuine median) with the graph model's score and verdict. "
     "A 'Network' switch moves the same account into the LLM-text scenario.",
     "Reuses the existing Content baseline (text only); no new detector is built. Comparison numbers come from the cached Tab 5 results. The LLM-text network for the example account is built once with build_graph and cached; the frozen models score it.",
     "Point at the two lanes: 'the text model never sees the graph, the graph model never sees the text'. Then pick a bot, switch Network to 'LLM-text scenario': the post now reads like a genuine user and the text verdict flips, while the graph features are identical (the app confirms this) and the graph verdict does not change. Finish on the camouflage bars: the graph family has its own blind spot."),
    ("Tab 10 - Future work", "Shows the examiner you know the limits and have a concrete plan.",
     "A roadmap table: item, why it matters, which research gap it closes, and status (Done / In progress / Planned). Done: structure-only vs text baseline, structural + temporal features with ablation, robustness scenarios, real dataset (Cresci-2015). "
     "Planned: newer real datasets (TwiBot-20/22), adversarial training against camouflage, SybilRank and Fraudar baselines, PyTorch Geometric for scale, streaming / inductive scoring, explainability (SHAP). "
     "A 'Known limitations' table: synthetic data, whole-graph GNN training, ablation with Random Forest only, Sybil algorithms cited but not implemented, each mapped to the roadmap item that addresses it.",
     "Static content; no computation.",
     "Say the limitations yourself before you are asked, then point to the roadmap row that fixes each one. Only the four implemented items are marked Done; do not claim more."),
]
for name, purpose, rep, back, tip in tabs:
    f.append(KeepTogether([P(name, H2),
        tbl([["Purpose", purpose], ["What you see", rep], ["Backend behind it", back], ["How to present it", tip]], [3, 14], head=False)]))
f += [Spacer(1, .3 * cm),
      P("Synthetic-mode sidebar: the sliders rebuild the whole experiment (new graph, new features, new training). The green box shows the network size, and the line below it confirms the 324 / 108 / 108 train / validation / test split.", B),
      PageBreak()]

# ---------------------------------------------------------------- 4 viva
f += [P("5. How to explain this to the invigilator", H1),
      P("The 2-minute pitch (memorize the shape, not the words)", H2),
      P("&ldquo;Fake accounts and bot networks are a growing problem, and most detectors rely on what an account <i>posts</i>. With AI language models, bots can now write convincing posts, "
        "so text-based detection is becoming unreliable. Our project asks a different question: <b>can we detect bots using only graph structure and timing</b> - who follows whom, when accounts were created, how regularly they act - "
        "and how well does that hold up when bots adapt?<br/><br/>"
        "We found three gaps in the literature: structure-only detection is never isolated from text; temporal signals are under-studied; and robustness to camouflage and AI content is rarely tested. "
        "We built a framework that compares eight detectors - from logistic regression to graph neural networks. Seven use only 17 structural and temporal features, and the eighth is a separate text-only baseline.<br/><br/>"
        "On 5,301 real Twitter accounts, we hid one seller of fake accounts during training and tested on that seller. A graph attention network caught 98 to 100 percent of the unseen seller's fakes, with no false alarms among 390 humans. "
        "The text-only model fell to 57 percent on the hardest seller. These fakes were bought in bulk and the data is from 2013, so we do not claim the same on today's bots.<br/><br/>"
        "In simulated attacks, AI-written text breaks the text model but not the graph models, while camouflage and sparse groups hurt several graph models. "
        "So the two approaches fail in opposite ways, which motivates structure-based defences.&rdquo;", Q),
      P("The 7-minute live demo script", H2),
      tbl([["Min", "Do this", "Say this"],
           ["0:00", "Real, Tab 1", "Text detectors are losing to AI writing, so we use structure and timing. Here is how the main model does on sellers it never trained on."],
           ["0:45", "Real, Tab 2: 'Ground truth', then 'Detector mistakes'", "Accounts are linked when they follow similar targets. Fakes from one seller form tight clusters."],
           ["1:30", "Real, Tab 4", "Eight models, same test accounts. Read fakes caught together with humans wrongly flagged."],
           ["2:15", "Real, Tab 5", "With only 10 of the seller's accounts present, Random Forest catches none of the INT fakes; GAT still works."],
           ["3:00", "Real, Tab 7: 'GAT mistakes'", "One fake it missed, and how its features compare with typical accounts."],
           ["3:30", "Real, Tab 8", "What this does not prove, and the faulty follower file we found and removed."],
           ["4:15", "Synthetic, Tab 5 heatmap (pre-run), then live attack", "Here we control the bots. The text baseline fails on AI text; several graph models fail on camouflage or sparse groups."],
           ["5:15", "Synthetic, Tab 9", "Same bot, new AI-written text: the text verdict flips, the graph features are identical."],
           ["6:00", "Synthetic, Tab 6", "On synthetic data, temporal features add value over static structure."],
           ["6:30", "Synthetic, Tab 10", "The roadmap: newer datasets, adversarial training, Sybil baselines. Close."]],
          [1.3, 5.2, 10.5]),
      ]
qa = [
    ("Is this real data?", "Yes. The main results use Cresci-2015: 5,301 real Twitter accounts, 1,950 verified humans and 3,351 fakes bought from three sellers. The synthetic mode is separate; we keep it because it lets us change bot behaviour one step at a time."),
    ("Your scores are nearly perfect - isn't that suspicious?", "Yes, and we treated it that way. We tested each feature alone and found a fault in one human group's follower file, so we removed every follower-based input and retrained. We also replaced the random split with unseen sellers and with batches of only 10 accounts. The scores stayed high mainly because these fakes were bought in bulk and follow the same targets. That makes them easier to find than a careful modern bot."),
    ("Would this work on Twitter/X today?", "We do not know. The data is from 2013, the fakes are bulk-bought, and the test humans come from the same two groups as the training humans. We would need newer data such as TwiBot-20 or TwiBot-22, which require permission from their authors."),
    ("How do you know the model did not just learn which group an account came from?", "We cannot rule it out completely, because humans and fakes were collected separately. We reduced the risk: no single feature we kept separates the two human groups with an AUC above 0.64, profile counts and follower data are excluded, and the main test uses a seller absent from training."),
    ("Is the unseen seller really unseen?", "Its labels are never used in training or validation. But its accounts are in the network without labels, so the model can see that they follow the same targets. That matches a platform scanning its own accounts, but it is not a test of a lone fake."),
    ("Why did Random Forest catch 0% of the small INT batches?", "It still ranked those fakes above nearly all humans (ROC-AUC 0.996), but their scores fell below the cut-off set on the validation accounts. With only 10 accounts the features shift, and a fixed threshold no longer fits."),
    ("Why choose GAT when it was the weakest under your synthetic attacks?", "The choice was made on real data, by a rule fixed before the final checks. The synthetic result is a real warning: a GAT trained on one behaviour can fail when bots change timing or structure. That is why adversarial training is on the roadmap."),
    ("Why not just use accuracy?", "It depends too much on the mix. In the synthetic network 17% are bots, so 'everyone is genuine' scores 83%. In the real data 63% are fake, so 'everyone is fake' scores 63%. We report fakes caught and humans wrongly flagged separately, and balanced accuracy, which weighs both equally."),
    ("What exactly is 'structure-only'?", "Models see node-level numbers computed from links and timestamps - degrees, clustering, reciprocity, community density, creation-time similarity - and, for the GNNs, neighbours' numbers. They never see post text. The text baseline is trained separately and never sees the graph."),
    ("Why do GNNs help?", "They combine an account's own features with those of its neighbours, so they can learn 'accounts surrounded by bot-like accounts are suspicious'. GraphSAGE averages neighbours; GAT learns attention weights over neighbours."),
    ("Why did the GNNs fail under some synthetic scenarios?", "They were trained on the baseline bot behaviour and learned boundaries tied to it. When the bots shift (for example timing becomes random), the feature distributions move outside what the model learned. That brittleness under distribution shift is a finding we will study further, for example with training on mixed behaviours."),
    ("How do you prevent data leakage?", "Scaler and models are fit on training accounts only, thresholds are set on validation, and metrics use test accounts only. Features are built without labels, but from the whole network, including test accounts. On real data we also screened each feature alone, using training accounts only, and that is how we found the faulty follower file."),
    ("What is Louvain?", "A community-detection algorithm that groups nodes to maximize modularity. We use it to find the community each account belongs to and compute that community's density and conductance."),
    ("How are coordinated groups detected, not just single accounts?", "In synthetic mode, where the groups are known, we take the flagged accounts, connect those with links, and treat each connected cluster of 3+ accounts as a detected group; group precision and recall compare them with the planted groups."),
    ("What are the limitations?", "The real data is old and its fakes were bulk-bought; lone fakes and other kinds of humans are untested; each model was trained once per test; camouflage and AI text are only simulated; SybilRank, CatchSync and Fraudar are cited but not implemented."),
    ("What is your contribution beyond existing work?", "A controlled framework that separates structure-only detection from content, adds temporal analysis, and quantifies robustness of classical and GNN detectors under specific bot-behaviour changes in one reproducible pipeline. On real data it adds tests on unseen sellers and small batches, and documents a fault in one group's follower file."),
    ("What will you do next?", "Request TwiBot-20/22, repeat training to measure variation between runs, scale the GNNs with mini-batches, add adversarial training against camouflage, and include the classic Sybil baselines for a complete comparison. Tab 10 shows the full roadmap with the research gap each item closes."),
]
for i, (q, a) in enumerate(qa):
    head = [P("Questions the invigilator may ask, with answers", H2)] if i == 0 else []
    f.append(KeepTogether(head + [P(f"<b>Q: {q}</b>", B), P(a, Q)]))
f += [P("What NOT to say", H2),
      *bl(["Do not say it detects bots on Twitter/X today. Say: 'on real accounts collected up to 2013'.",
           "Do not say it never flags humans. Say: 'none of the 390 held-out humans, from the same two groups used in training'.",
           "Do not say it catches lone fakes; that is untested.",
           "Do not say GNNs are always best. GAT won on the real data, but it was the most brittle under the synthetic attacks.",
           "Do not present 100% as the achievement; present the unseen-seller and small-batch tests, and the synthetic robustness drop, as the results.",
           "Do not show Twitter IDs or tweets from the dataset; it covers real people and is for research use only.",
           "Do not claim the Sybil algorithms are implemented."]),
      P("6. Pre-demo checklist", H1),
      *bl(["Run the app 30 minutes before: double-click run_demo.bat, open http://localhost:8501, wait for the green box to appear in the sidebar.",
           "The app opens on real data. If it opens in Synthetic mode instead, the data/ folder is missing on this computer; run 'python -m botlab.setup_data' beforehand (about 40 minutes).",
           "Open real Tab 2 once so the drawing is cached, and press the real Tab 6 button once.",
           "Then switch to Synthetic and wait about 30 seconds for it to train.",
           "Keep the default seed (7) so the numbers in this PDF match the screen.",
           "In synthetic mode, open Tab 5 and press 'Run all 6 scenarios' once so the heatmap is cached (about 1 minute). Tabs 8 and 9 reuse these results, so their numbers appear immediately afterwards. Open Tab 6 once as well.",
           "In synthetic Tab 9, switch the Network to 'LLM-text scenario' once before the review so that network is cached, then switch back.",
           "Do not change the synthetic sidebar sliders during the demo unless you want to re-train (about 30 seconds).",
           "Have a backup: take screenshots of real tabs 1, 2, 4, 5 and synthetic tabs 5 and 9 in case the laptop misbehaves.",
           "Know where the code is: botlab/core.py (pipeline), botlab/real_data.py and botlab/train.py (real data), app.py (interface)."])]


def foot(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(2 * cm, 1.2 * cm, "Fake Account & Bot Network Detection - Application walkthrough and viva guide")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()

SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                  title="Application Walkthrough and Viva Guide").build(f, onFirstPage=foot, onLaterPages=foot)
print("ok")
