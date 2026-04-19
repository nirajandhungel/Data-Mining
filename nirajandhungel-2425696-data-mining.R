## =============================================================
##  A2_Nirajan_Dhungel_FINAL_PRO.R
##  CIS007-2 — Advanced Data Mining | Bank Marketing Prediction
##  Models  : Decision Tree (Gini & InfoGain) | ANN | RF | GBM | AdaBoost
##  Experiments: 5 scenarios — threshold, cost, complexity, weighting
##  FIXES   : (1) Scaling leakage fixed (fit on train only)
##            (2) Threshold tuning leakage fixed (val set used)
##            (3) ANN one-hot encoding (no fake ordinal encoding)
##            (4) Gini vs Information Gain experiment added
## =============================================================
## HOW TO RUN:
##   1. Session → Set Working Directory → To Source File Location
##   2. Place "bank-additional.csv" in the same folder
##   3. Source the file or run section by section (Ctrl+Enter)
##   NOTE: GBM (cv.folds=5) and RF (ntree=500) take ~1-2 min each
## =============================================================

## =============================================================
## SECTION 0: PACKAGES
## =============================================================

required_pkgs <- c("rpart", "rpart.plot", "nnet", "randomForest",
                   "gbm", "adabag", "pROC", "caret")
for (pkg in required_pkgs) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
  library(pkg, character.only = TRUE)
}

## =============================================================
## SECTION 1: DATA LOADING & PREPARATION
## =============================================================

cat("\n========== SECTION 1: DATA ==========\n")

Mydata <- read.csv("bank-additional.csv", sep = ";", stringsAsFactors = TRUE)
Mydata <- na.omit(Mydata)
Mydata <- Mydata[, !names(Mydata) %in% "duration"]   # remove data leakage feature
Mydata$y <- factor(Mydata$y, levels = c("no", "yes"))

cat("Dataset: Rows =", nrow(Mydata), "| Cols =", ncol(Mydata), "\n")
cat("Class distribution (%):\n")
print(round(prop.table(table(Mydata$y)) * 100, 2))
cat("Class imbalance ratio:", round(sum(Mydata$y=="no") / sum(Mydata$y=="yes"), 2), ":1\n")

## ── Stratified 70/30 split — preserves minority class proportion ──
set.seed(42)
train_idx <- unlist(tapply(seq_len(nrow(Mydata)), Mydata$y,
                           function(i) sample(i, length(i) * 0.7)))
Train_full <- Mydata[train_idx, ]
Test       <- Mydata[-train_idx, ]

## ── Further split Train into Train (80%) + Validation (20%) ──────
## FIX: Threshold must be tuned on Validation, NOT Test (avoids leakage)
set.seed(42)
val_idx    <- sample(seq_len(nrow(Train_full)), size = floor(0.2 * nrow(Train_full)))
Val        <- Train_full[val_idx, ]
Train      <- Train_full[-val_idx, ]

cat("Train:", nrow(Train), "| Val:", nrow(Val), "| Test:", nrow(Test), "\n")
cat("Train +ve class:", round(mean(Train$y == "yes") * 100, 2), "%\n")
cat("Val   +ve class:", round(mean(Val$y   == "yes") * 100, 2), "%\n")
cat("Test  +ve class:", round(mean(Test$y  == "yes") * 100, 2), "%\n")

## ── ANN preprocessing: one-hot encoding (FIX: no fake ordinal encoding) ──
## FIX: Use dummyVars for proper categorical encoding in ANN
dummies  <- dummyVars(y ~ ., data = Mydata)
X_all    <- predict(dummies, newdata = Mydata)  # full dataset (index-aligned)

## FIX: Fit min-max scaler ONLY on Train, then apply to Val and Test
train_x_raw <- X_all[train_idx[-val_idx], ]
val_x_raw   <- X_all[train_idx[val_idx],  ]
test_x_raw  <- X_all[-train_idx, ]

col_min  <- apply(train_x_raw, 2, min)
col_max  <- apply(train_x_raw, 2, max)
scale_mm <- function(mat) sweep(sweep(mat, 2, col_min, "-"), 2,
                                 col_max - col_min + 1e-9, "/")

tr_x <- scale_mm(train_x_raw)
va_x <- scale_mm(val_x_raw)
te_x <- scale_mm(test_x_raw)
tr_y <- class.ind(Train$y)

## =============================================================
## SECTION 2: UTILITY FUNCTIONS
## =============================================================

# Asymmetric cost: missing a subscriber (FN=$50) costs 6.25x a wasted call (FP=$8)
cost_fn <- function(fp, fn, cfp = 8, cfn = 50) fp * cfp + fn * cfn

# Full evaluation: accuracy, precision, recall, F1, AUC, FP, FN, cost
get_metrics <- function(actual, predicted, probs = NULL, cfp = 8, cfn = 50) {
  a  <- as.character(actual); p <- as.character(predicted)
  tp <- sum(a=="yes" & p=="yes"); fp <- sum(a=="no"  & p=="yes")
  fn <- sum(a=="yes" & p=="no");  tn <- sum(a=="no"  & p=="no")
  acc  <- (tp + tn) / length(a)
  prec <- ifelse(tp + fp > 0, tp / (tp + fp), 0)
  rec  <- ifelse(tp + fn > 0, tp / (tp + fn), 0)
  f1   <- ifelse(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)
  auc_v <- if (!is.null(probs))
    tryCatch(as.numeric(auc(roc(a, probs, quiet = TRUE))), error = function(e) NA)
  else NA
  list(Acc=round(acc,4), Prec=round(prec,4), Rec=round(rec,4),
       F1=round(f1,4), AUC=round(auc_v,4),
       TP=tp, FP=fp, FN=fn, TN=tn, Missed=fn,
       Cost=cost_fn(fp, fn, cfp, cfn))
}

## FIX: Tune threshold on VALIDATION set, not Test set
tune_threshold <- function(probs, actual, range = seq(0.05, 0.60, 0.01),
                           cfp = 8, cfn = 50) {
  costs <- sapply(range, function(t) {
    p <- factor(ifelse(probs > t, "yes", "no"), levels = c("no", "yes"))
    cost_fn(sum(as.character(actual)=="no"  & as.character(p)=="yes"),
            sum(as.character(actual)=="yes" & as.character(p)=="no"), cfp, cfn)
  })
  range[which.min(costs)]
}

# Console summary line
print_metrics <- function(name, m) {
  cat(sprintf("  %-18s | Cost:%7d | AUC:%.4f | Recall:%.4f | F1:%.4f | FP:%5d | FN:%5d | Missed:%5d\n",
              name, m$Cost, m$AUC, m$Rec, m$F1, m$FP, m$FN, m$Missed))
}

all_results <- list(); all_probs <- list(); all_preds <- list()

## =============================================================
## SECTION 3: MODEL TRAINING
## =============================================================

cat("\n========== SECTION 3: MODEL TRAINING ==========\n")

## ── 3.1a DECISION TREE — Gini (default, asymmetric loss) ──────
cat("\n[3.1a] Decision Tree — Gini criterion (cost-matrix, FN penalised 6x)...\n")
dt_gini <- rpart(y ~ ., data = Train, method = "class",
                 parms   = list(split = "gini",
                                loss  = matrix(c(0,1,6,0), 2, 2)),
                 control = rpart.control(cp = 0.0005, minsplit = 10, maxdepth = 10))

prob_dt_gini <- predict(dt_gini, Val, type = "prob")[, "yes"]  # tune on Val
t_dt_gini    <- tune_threshold(prob_dt_gini, Val$y)
prob_dt_gini_test <- predict(dt_gini, Test, type = "prob")[, "yes"]
pred_dt_gini <- factor(ifelse(prob_dt_gini_test > t_dt_gini, "yes", "no"), levels=c("no","yes"))
res_dt_gini  <- get_metrics(Test$y, pred_dt_gini, prob_dt_gini_test)
print_metrics("DT (Gini)", res_dt_gini)
cat("  Optimal threshold (val):", t_dt_gini, "\n")
all_results[["DT (Gini)"]] <- res_dt_gini
all_probs[["DT (Gini)"]]   <- prob_dt_gini_test
all_preds[["DT (Gini)"]]   <- pred_dt_gini

## ── 3.1b DECISION TREE — Information Gain ─────────────────────
cat("\n[3.1b] Decision Tree — Information Gain criterion...\n")
dt_info <- rpart(y ~ ., data = Train, method = "class",
                 parms   = list(split = "information",
                                loss  = matrix(c(0,1,6,0), 2, 2)),
                 control = rpart.control(cp = 0.0005, minsplit = 10, maxdepth = 10))

prob_dt_info_val  <- predict(dt_info, Val,  type = "prob")[, "yes"]
t_dt_info         <- tune_threshold(prob_dt_info_val, Val$y)
prob_dt_info_test <- predict(dt_info, Test, type = "prob")[, "yes"]
pred_dt_info      <- factor(ifelse(prob_dt_info_test > t_dt_info, "yes","no"), levels=c("no","yes"))
res_dt_info       <- get_metrics(Test$y, pred_dt_info, prob_dt_info_test)
print_metrics("DT (InfoGain)", res_dt_info)
cat("  Optimal threshold (val):", t_dt_info, "\n")
all_results[["DT (InfoGain)"]] <- res_dt_info
all_probs[["DT (InfoGain)"]]   <- prob_dt_info_test
all_preds[["DT (InfoGain)"]]   <- pred_dt_info

## ── 3.2 ANN ────────────────────────────────────────────────────
cat("\n[3.2] ANN (one-hot encoded, size=10, decay=0.01, softmax, maxit=300)...\n")
set.seed(42)
ann <- nnet(tr_x, tr_y, size = 10, maxit = 300,
            softmax = TRUE, decay = 0.01, trace = FALSE)

prob_ann_val  <- predict(ann, va_x)[, 2]
t_ann         <- tune_threshold(prob_ann_val, Val$y)
prob_ann_test <- predict(ann, te_x)[, 2]
pred_ann      <- factor(ifelse(prob_ann_test > t_ann, "yes", "no"), levels=c("no","yes"))
res_ann       <- get_metrics(Test$y, pred_ann, prob_ann_test)
print_metrics("ANN", res_ann)
cat("  Optimal threshold (val):", t_ann, "\n")
all_results[["ANN"]] <- res_ann
all_probs[["ANN"]]   <- prob_ann_test
all_preds[["ANN"]]   <- pred_ann

## ── 3.3 RANDOM FOREST ──────────────────────────────────────────
cat("\n[3.3] Random Forest (ntree=500, classwt yes=3)...\n")
set.seed(42)
rf <- randomForest(y ~ ., data = Train,
                   ntree = 500, mtry = floor(sqrt(ncol(Train) - 1)),
                   nodesize = 5, classwt = c("no" = 1, "yes" = 3))

prob_rf_val  <- predict(rf, Val,  type = "prob")[, 2]
t_rf         <- tune_threshold(prob_rf_val, Val$y)
prob_rf_test <- predict(rf, Test, type = "prob")[, 2]
pred_rf      <- factor(ifelse(prob_rf_test > t_rf, "yes", "no"), levels=c("no","yes"))
res_rf       <- get_metrics(Test$y, pred_rf, prob_rf_test)
print_metrics("Random Forest", res_rf)
cat("  Optimal threshold (val):", t_rf, "\n")
all_results[["Random Forest"]] <- res_rf
all_probs[["Random Forest"]]   <- prob_rf_test
all_preds[["Random Forest"]]   <- pred_rf

## ── 3.4 GBM ────────────────────────────────────────────────────
cat("\n[3.4] GBM (bernoulli, 1000 trees, cv.folds=5)...\n")
Train_gbm <- Train; Val_gbm <- Val; Test_gbm <- Test
Train_gbm$y_num <- ifelse(Train$y == "yes", 1, 0)
Val_gbm$y_num   <- ifelse(Val$y   == "yes", 1, 0)
Test_gbm$y_num  <- ifelse(Test$y  == "yes", 1, 0)

set.seed(42)
gbm_model <- gbm(y_num ~ . - y, data = Train_gbm,
                 distribution = "bernoulli", n.trees = 1000,
                 interaction.depth = 3, shrinkage = 0.01,
                 cv.folds = 5, verbose = FALSE)
best_iter <- gbm.perf(gbm_model, method = "cv", plot.it = FALSE)
cat("  CV-optimal trees:", best_iter, "\n")

prob_gbm_val  <- predict(gbm_model, Val_gbm,  n.trees = best_iter, type = "response")
t_gbm         <- tune_threshold(prob_gbm_val, Val$y, seq(0.10, 0.50, 0.01))
prob_gbm_test <- predict(gbm_model, Test_gbm, n.trees = best_iter, type = "response")
pred_gbm      <- factor(ifelse(prob_gbm_test > t_gbm, "yes", "no"), levels=c("no","yes"))
res_gbm       <- get_metrics(Test$y, pred_gbm, prob_gbm_test)
print_metrics("GBM", res_gbm)
cat("  Optimal threshold (val):", t_gbm, "\n")
all_results[["GBM"]] <- res_gbm
all_probs[["GBM"]]   <- prob_gbm_test
all_preds[["GBM"]]   <- pred_gbm

## ── 3.5 ADABOOST ───────────────────────────────────────────────
cat("\n[3.5] AdaBoost (mfinal=75, maxdepth=3)...\n")
set.seed(42)
ada      <- boosting(y ~ ., data = Train, mfinal = 75,
                     control = rpart.control(maxdepth = 3))
pred_obj_val  <- predict(ada, Val)
prob_ada_val  <- pred_obj_val$prob[, 2]
t_ada         <- tune_threshold(prob_ada_val, Val$y)
pred_obj_test <- predict(ada, Test)
prob_ada_test <- pred_obj_test$prob[, 2]
pred_ada      <- factor(ifelse(prob_ada_test > t_ada, "yes", "no"), levels=c("no","yes"))
res_ada       <- get_metrics(Test$y, pred_ada, prob_ada_test)
print_metrics("AdaBoost", res_ada)
cat("  Optimal threshold (val):", t_ada, "\n")
all_results[["AdaBoost"]] <- res_ada
all_probs[["AdaBoost"]]   <- prob_ada_test
all_preds[["AdaBoost"]]   <- pred_ada

## =============================================================
## SECTION 4: BASELINE RESULTS TABLE + GINI vs INFOGAIN SUMMARY
## =============================================================

cat("\n========== SECTION 4: BASELINE RESULTS (VAL-TUNED THRESHOLD) ==========\n")

df <- data.frame(
  Model    = names(all_results),
  Cost     = sapply(all_results, `[[`, "Cost"),
  Accuracy = sapply(all_results, `[[`, "Acc"),
  Recall   = sapply(all_results, `[[`, "Rec"),
  F1       = sapply(all_results, `[[`, "F1"),
  AUC      = sapply(all_results, `[[`, "AUC"),
  FP       = sapply(all_results, `[[`, "FP"),
  FN       = sapply(all_results, `[[`, "FN"),
  Missed   = sapply(all_results, `[[`, "Missed"),
  row.names = NULL
)
df <- df[order(df$Cost), ]; rownames(df) <- NULL

cat(rep("=", 78), sep=""); cat("\n")
cat(sprintf("%-18s %7s %8s %7s %7s %7s %5s %5s %7s\n",
            "Model","Cost","Accuracy","Recall","F1","AUC","FP","FN","Missed"))
cat(rep("-", 78), sep=""); cat("\n")
for (i in seq_len(nrow(df))) {
  tag <- if (i == 1) " << BEST" else ""
  cat(sprintf("%-18s %7d %8.4f %7.4f %7.4f %7.4f %5d %5d %7d%s\n",
              df$Model[i], df$Cost[i], df$Accuracy[i],
              df$Recall[i], df$F1[i], df$AUC[i],
              df$FP[i], df$FN[i], df$Missed[i], tag))
}
cat(rep("=", 78), sep=""); cat("\n")
cat(">> BEST MODEL:", df$Model[1], "| Cost:", df$Cost[1],
    "| Missed subscribers:", df$Missed[1], "\n")

## ── Gini vs InfoGain quick comparison ─────────────────────────
cat("\n--- Gini vs Information Gain Decision Tree Comparison ---\n")
cat(sprintf("  %-18s | Cost:%7d | AUC:%.4f | Recall:%.4f | F1:%.4f\n",
            "DT (Gini)", res_dt_gini$Cost, res_dt_gini$AUC, res_dt_gini$Rec, res_dt_gini$F1))
cat(sprintf("  %-18s | Cost:%7d | AUC:%.4f | Recall:%.4f | F1:%.4f\n",
            "DT (InfoGain)", res_dt_info$Cost, res_dt_info$AUC, res_dt_info$Rec, res_dt_info$F1))
winner <- if (res_dt_gini$Cost <= res_dt_info$Cost) "Gini" else "Information Gain"
cat("  >> Lower cost criterion:", winner, "\n")

## =============================================================
## SECTION 5: VISUALISATIONS
## =============================================================

cat("\n========== SECTION 5: VISUALISATIONS ==========\n")

mdl_cols <- c("forestgreen", rep("steelblue4", nrow(df) - 1))
roc_cols  <- c("forestgreen","steelblue4","tomato","purple3","darkorange2","deeppink3","cyan4")

## ── Plot 5a: 2×2 Performance Bar Charts ────────────────────────
par(mfrow = c(2, 2), mar = c(9, 4, 3, 1))

barplot(df$Cost, names.arg = df$Model, col = mdl_cols, las = 2,
        main = "Total Campaign Cost (Lower = Better)", ylab = "Cost ($)")
abline(h = min(df$Cost), lty = 2, col = "darkgreen")

barplot(df$AUC, names.arg = df$Model, col = mdl_cols, las = 2,
        main = "AUC — Discriminative Power", ylab = "AUC", ylim = c(0.6, 1))

barplot(df$Recall, names.arg = df$Model, col = mdl_cols, las = 2,
        main = "Recall — Subscriber Capture Rate", ylab = "Recall", ylim = c(0, 1))

barplot(df$F1, names.arg = df$Model, col = mdl_cols, las = 2,
        main = "F1 Score — Precision-Recall Balance", ylab = "F1", ylim = c(0, 1))

## ── Plot 5b: Gini vs InfoGain comparison ───────────────────────
par(mfrow = c(1, 3), mar = c(5, 5, 4, 1))
gi_names  <- c("DT (Gini)", "DT (InfoGain)")
gi_cols   <- c("steelblue4", "darkorange2")
barplot(c(res_dt_gini$Cost,   res_dt_info$Cost),   names.arg=gi_names, col=gi_cols,
        las=1, main="Gini vs InfoGain\nTotal Cost", ylab="Cost ($)")
barplot(c(res_dt_gini$AUC,    res_dt_info$AUC),    names.arg=gi_names, col=gi_cols,
        las=1, main="Gini vs InfoGain\nAUC", ylab="AUC", ylim=c(0,1))
barplot(c(res_dt_gini$Missed, res_dt_info$Missed), names.arg=gi_names, col=gi_cols,
        las=1, main="Gini vs InfoGain\nMissed Subscribers", ylab="Missed Count")

## ── Plot 5c: FP vs FN vs Missed per model ──────────────────────
par(mfrow = c(1, 1), mar = c(9, 5, 4, 2))
fp_fn_miss <- rbind(df$FP, df$FN, df$Missed)
colnames(fp_fn_miss) <- df$Model
barplot(fp_fn_miss, beside = TRUE, col = c("tomato", "orange", "firebrick"),
        las = 2, main = "FP | FN | Missed Customers per Model",
        ylab = "Count", ylim = c(0, max(fp_fn_miss) * 1.3))
legend("topright", legend = c("FP ($8/wasted call)", "FN ($50/missed sub)", "Missed Customers"),
       fill = c("tomato", "orange", "firebrick"), cex = 0.85)

## ── Plot 5d: Missed subscribers bar ────────────────────────────
par(mar = c(9, 5, 4, 2))
miss_cols <- ifelse(df$Missed == min(df$Missed), "firebrick", "salmon")
barplot(df$Missed, names.arg = df$Model, col = miss_cols, las = 2,
        main = "Missed Subscribers per Model (Lower = Fewer Lost Customers)",
        ylab = "Missed Subscribers (FN)")
abline(h = min(df$Missed), lty = 2, col = "firebrick")
text(x = 1.5, y = min(df$Missed) + 5,
     labels = paste("Min:", min(df$Missed)), col = "firebrick", cex = 0.85)

## ── Plot 5e: ROC Curves — all models ───────────────────────────
par(mar = c(5, 4, 4, 2))
plot(NULL, xlim = c(1, 0), ylim = c(0, 1),
     xlab = "Specificity", ylab = "Sensitivity", main = "ROC Curves — All Models")
abline(a = 1, b = -1, lty = 2, col = "gray70")
roc_labels <- character(nrow(df))
for (i in seq_len(nrow(df))) {
  nm <- df$Model[i]
  r  <- roc(Test$y, all_probs[[nm]], quiet = TRUE)
  lines(r, col = roc_cols[i], lwd = 2)
  roc_labels[i] <- sprintf("%s (AUC=%.3f)", nm, df$AUC[i])
}
legend("bottomright", legend = roc_labels, col = roc_cols[seq_len(nrow(df))],
       lwd = 2, cex = 0.72)

## ── Plot 5f: Cost vs Recall scatter ────────────────────────────
par(mar = c(5, 5, 4, 2))
plot(df$Recall, df$Cost, pch = 19, cex = 1.8,
     col = roc_cols[seq_len(nrow(df))],
     xlab = "Recall (Subscriber Capture Rate)",
     ylab = "Total Campaign Cost ($)",
     main = "Cost vs Recall Trade-off (Ideal: bottom-right)")
text(df$Recall, df$Cost, labels = df$Model, pos = 3, cex = 0.72)
par(mfrow = c(1,1), mar = c(5,4,4,2))

## =============================================================
## SECTION 6: STATISTICAL TESTS
## =============================================================

cat("\n========== SECTION 6: STATISTICAL TESTS ==========\n")

## ── [1] Chi-Squared: Gini vs InfoGain prediction independence ──
cat("\n--- [1] Chi-Squared: DT Gini vs DT InfoGain Predictions ---\n")
tab_chisq    <- table(Gini = pred_dt_gini, InfoGain = pred_dt_info)
print(tab_chisq)
chisq_result <- chisq.test(tab_chisq)
print(chisq_result)
cat(">> Gini and InfoGain are", ifelse(chisq_result$p.value < 0.05,
    "SIGNIFICANTLY DIFFERENT", "not significantly different"),
    sprintf("(p=%.2e)\n", chisq_result$p.value))

## ── [2] McNemar's: GBM vs RF paired error comparison ───────────
cat("\n--- [2] McNemar's Test: GBM vs RF Paired Errors ---\n")
gbm_ok <- as.integer(pred_gbm == Test$y)
rf_ok  <- as.integer(pred_rf  == Test$y)
mcn_tab    <- table(GBM_correct = gbm_ok, RF_correct = rf_ok)
print(mcn_tab)
mcn_result <- mcnemar.test(mcn_tab)
print(mcn_result)
cat(">> GBM", ifelse(mcn_result$p.value < 0.05,
    "SIGNIFICANTLY outperforms", "does NOT significantly outperform"),
    sprintf("RF (p=%.2e)\n", mcn_result$p.value))

## ── [3] KS Test: GBM vs RF probability distributions ───────────
cat("\n--- [3] KS Test: GBM vs RF Probability Distributions ---\n")
ks_result <- suppressWarnings(ks.test(prob_gbm_test, prob_rf_test))
print(ks_result)
cat(">> GBM vs RF distributions are",
    ifelse(ks_result$p.value < 0.05, "SIGNIFICANTLY DIFFERENT", "similar"),
    sprintf("(p=%.2e, D=%.4f)\n", ks_result$p.value, ks_result$statistic))

## ── [4] Bootstrap t-test: GBM vs RF cost distributions ─────────
cat("\n--- [4] Bootstrap t-Test: GBM vs RF Cost (n=1000) ---\n")
set.seed(42)
bootstrap_cost <- function(preds, actual, n = 1000) {
  sapply(seq_len(n), function(i) {
    idx <- sample(length(actual), replace = TRUE)
    cost_fn(sum(actual[idx]=="no"  & preds[idx]=="yes"),
            sum(actual[idx]=="yes" & preds[idx]=="no"))
  })
}
boot_gbm <- bootstrap_cost(pred_gbm, Test$y)
boot_rf  <- bootstrap_cost(pred_rf,  Test$y)
t_res    <- t.test(boot_rf, boot_gbm)
print(t_res)
cat(sprintf(">> Bootstrap means — RF: $%.0f | GBM: $%.0f | GBM saving vs RF: $%.0f\n",
            mean(boot_rf), mean(boot_gbm), mean(boot_rf) - mean(boot_gbm)))

par(mar = c(5, 5, 4, 2))
boxplot(list("Random Forest" = boot_rf, "GBM" = boot_gbm),
        col = c("steelblue4", "forestgreen"), outline = FALSE, las = 1,
        main = "Bootstrap Cost Distribution: RF vs GBM (n=1000 resamples)",
        ylab = "Simulated Campaign Cost ($)")
abline(h = mean(boot_gbm), lty = 2, col = "darkgreen", lwd = 1.5)
abline(h = mean(boot_rf),  lty = 2, col = "darkblue",  lwd = 1.5)
legend("topright", legend = c("GBM mean", "RF mean"),
       lty = 2, col = c("darkgreen","darkblue"), lwd = 1.5, cex = 0.85)

## =============================================================
## SECTION 7: PCA + VARIABLE IMPORTANCE
## =============================================================

cat("\n========== SECTION 7: PCA + VARIABLE IMPORTANCE ==========\n")

## ── 7a: PCA on train-scaled features ──────────────────────────
cat("\n--- PCA (computed on train-scaled one-hot features) ---\n")
pca     <- prcomp(tr_x, center = TRUE, scale. = TRUE)
var_exp <- pca$sdev^2 / sum(pca$sdev^2)
cum_var <- cumsum(var_exp)
n_90    <- which(cum_var >= 0.90)[1]

cat(sprintf("  PCs needed for 90%% variance: %d / %d\n", n_90, ncol(tr_x)))
cat(sprintf("  PC1: %.1f%% | PC2: %.1f%% | PC3: %.1f%%\n",
            var_exp[1]*100, var_exp[2]*100, var_exp[3]*100))

par(mfrow = c(1, 2), mar = c(5, 4, 4, 2))
plot(var_exp[1:15]*100, type="b", pch=19, col="steelblue4", lwd=2,
     xlab="Principal Component", ylab="Variance Explained (%)",
     main="PCA Scree Plot (Top 15 PCs)",
     ylim=c(0, max(var_exp[1:15]*100)*1.15))
lines(cum_var[1:15]*100, type="b", pch=17, col="tomato", lwd=2, lty=2)
abline(h=90, lty=3, col="gray50")
legend("topright", legend=c("Individual","Cumulative","90% line"),
       col=c("steelblue4","tomato","gray50"), lty=c(1,2,3),
       pch=c(19,17,NA), lwd=2, cex=0.8)

set.seed(42)
ns  <- 3000
sub <- c(sample(which(Train$y=="no"), min(round(ns*mean(Train$y=="no")), sum(Train$y=="no"))),
         sample(which(Train$y=="yes"), min(ns - round(ns*mean(Train$y=="no")), sum(Train$y=="yes"))))
pca_sub  <- predict(pca, tr_x[sub, ])
pcol     <- ifelse(Train$y[sub]=="yes", "tomato", "steelblue4")
plot(pca_sub[,1], pca_sub[,2],
     col=adjustcolor(pcol, 0.45), pch=20, cex=0.7,
     xlab=sprintf("PC1 (%.1f%%)", var_exp[1]*100),
     ylab=sprintf("PC2 (%.1f%%)", var_exp[2]*100),
     main="PCA — PC1 vs PC2 by Subscription Class")
legend("topright", legend=c("No subscription","Subscribed"),
       col=c("steelblue4","tomato"), pch=20, cex=0.9, pt.cex=1.5)

## ── 7b: Variable Importance ────────────────────────────────────
## ── 7b: Variable Importance ────────────────────────────────────
par(mfrow = c(1, 2), mar = c(5, 8, 3, 1))
rf_imp <- importance(rf)
rf_ord <- sort(rf_imp[, "MeanDecreaseGini"])
top_n  <- min(15, length(rf_ord))
barplot(tail(rf_ord, top_n), names.arg=names(tail(rf_ord, top_n)),
        horiz=TRUE, las=1, col="steelblue4",
        main="RF Variable Importance\n(Mean Decrease Gini)",
        xlab="Mean Decrease Gini", cex.names=0.75)

gbm_sum <- summary(gbm_model, n.trees=best_iter, plotit=FALSE, order=FALSE)
gbm_ord <- gbm_sum[order(gbm_sum$rel.inf),]
top_gbm <- tail(gbm_ord, top_n)
barplot(top_gbm$rel.inf, names.arg=top_gbm$var,
        horiz=TRUE, las=1, col="forestgreen",
        main="GBM Variable Importance\n(Relative Influence %)",
        xlab="Relative Influence (%)", cex.names=0.75)
par(mfrow=c(1,1), mar=c(5,4,4,2))
cat("\n  Top 5 RF features:\n");  print(tail(rf_ord, 5))
cat("\n  Top 5 GBM features:\n"); print(tail(gbm_ord, 5))

## ── 7c: Decision Tree Diagrams — Gini vs InfoGain ─────────────
cat("\n--- Decision Tree Diagrams (Gini pruned cp=0.003 | InfoGain pruned cp=0.003) ---\n")
par(mfrow = c(1, 2), mar = c(1, 1, 2, 1))
rpart.plot(prune(dt_gini, cp = 0.003), type=4, extra=104, fallen.leaves=TRUE,
           main="DT — Gini (pruned cp=0.003)",
           cex=0.6, box.palette=list("tomato","steelblue4"))
rpart.plot(prune(dt_info, cp = 0.003), type=4, extra=104, fallen.leaves=TRUE,
           main="DT — InfoGain (pruned cp=0.003)",
           cex=0.6, box.palette=list("tomato","steelblue4"))
par(mfrow=c(1,1), mar=c(5,4,4,2))
cat("  Full Gini tree nodes:", nrow(dt_gini$frame),
    "| Full InfoGain tree nodes:", nrow(dt_info$frame), "\n")

## =============================================================
## SECTION 8: FIVE EXPERIMENTS
## =============================================================
##  EXP 1 — Default threshold (0.5) vs val-tuned: scenario gap
##  EXP 2 — High recall mode (threshold=0.1): maximise subscriber capture
##  EXP 3 — Balanced cost (FP=FN=$1): symmetric cost baseline
##  EXP 4 — Strong class weighting + deeper GBM: push minority learning
##  EXP 5 — Larger ANN (size=20, decay=0.005): complexity impact
## =============================================================

cat("\n========== SECTION 8: FIVE EXPERIMENTS ==========\n")

exp_list <- list()

eval_at <- function(probs, actual, thresh, cfp=8, cfn=50) {
  pred <- factor(ifelse(probs > thresh, "yes", "no"), levels=c("no","yes"))
  get_metrics(actual, pred, probs, cfp, cfn)
}

## ── EXP 1: Default threshold 0.50 vs val-tuned ──────────────────
cat("\n--- EXP 1: Default Threshold (0.50) vs Val-Tuned ---\n")
for (nm in c("ANN","GBM","AdaBoost")) {
  r <- eval_at(all_probs[[nm]], Test$y, 0.5)
  cat(sprintf("  %-10s t=0.50 | Cost:%7d | Recall:%.4f | Missed:%5d\n",
              nm, r$Cost, r$Rec, r$Missed))
  exp_list[[paste0(nm,"_Exp1_Def")]] <- c(r, list(Experiment="Exp1",Label=paste0(nm,"_Default")))
}
cat("  --- val-tuned (from Section 4) ---\n")
for (nm in c("ANN","GBM","AdaBoost")) {
  r <- all_results[[nm]]
  cat(sprintf("  %-10s val-opt | Cost:%7d | Recall:%.4f | Missed:%5d\n",
              nm, r$Cost, r$Rec, r$Missed))
  exp_list[[paste0(nm,"_Exp1_Opt")]] <- c(r, list(Experiment="Exp1",Label=paste0(nm,"_Opt")))
}

e1_models <- c("ANN","GBM","AdaBoost")
e1_def  <- sapply(e1_models, function(m) eval_at(all_probs[[m]], Test$y, 0.5)$Cost)
e1_opt  <- sapply(e1_models, function(m) all_results[[m]]$Cost)
e1_mat  <- rbind(e1_def, e1_opt)
par(mar=c(7,5,4,2))
bp_e1 <- barplot(e1_mat, beside=TRUE, col=c("salmon","forestgreen"),
                 names.arg=e1_models, las=1,
                 main="EXP 1: Default (0.50) vs Val-Tuned Threshold",
                 ylab="Total Campaign Cost ($)")
legend("topright", legend=c("Default t=0.50","Val-tuned threshold"),
       fill=c("salmon","forestgreen"), cex=0.85)
text(bp_e1, e1_mat + 300, labels=format(e1_mat, big.mark=","), cex=0.68, srt=45)

## ── EXP 2: High recall mode — threshold = 0.10 ──────────────────
cat("\n--- EXP 2: High Recall Mode (threshold=0.10) ---\n")
for (nm in c("ANN","GBM","AdaBoost")) {
  r <- eval_at(all_probs[[nm]], Test$y, 0.10)
  cat(sprintf("  %-10s t=0.10 | Cost:%7d | Recall:%.4f | FP:%5d | FN:%5d | Missed:%5d\n",
              nm, r$Cost, r$Rec, r$FP, r$FN, r$Missed))
  exp_list[[paste0(nm,"_Exp2")]] <- c(r, list(Experiment="Exp2",Label=paste0(nm,"_HighRecall")))
}

thresh_range <- seq(0.05, 0.50, 0.05)
gbm_rec  <- sapply(thresh_range, function(t) eval_at(prob_gbm_test, Test$y, t)$Rec)
gbm_miss <- sapply(thresh_range, function(t) eval_at(prob_gbm_test, Test$y, t)$Missed)

par(mar=c(5,5,4,5))
plot(thresh_range, gbm_rec, type="b", pch=19, col="forestgreen", lwd=2,
     xlab="Decision Threshold", ylab="Recall (GBM)",
     main="EXP 2: GBM — Recall & Missed Across Thresholds", ylim=c(0,1))
par(new=TRUE)
plot(thresh_range, gbm_miss, type="b", pch=17, col="firebrick", lwd=2,
     axes=FALSE, xlab="", ylab="")
axis(side=4, col="firebrick", col.axis="firebrick")
mtext("Missed Subscribers", side=4, line=3, col="firebrick", cex=0.9)
abline(v=t_gbm, lty=2, col="gray50")
text(t_gbm + 0.01, 0.9, paste("Val-opt:", t_gbm), cex=0.8, col="gray30")
legend("topright", legend=c("Recall","Missed Subscribers"),
       col=c("forestgreen","firebrick"), lty=1, pch=c(19,17), lwd=2, cex=0.85)

## ── EXP 3: Balanced cost (FP=$1, FN=$1) ────────────────────────
## ── EXP 3: Balanced cost (FP=$1, FN=$1) ────────────────────────
cat("\n--- EXP 3: Balanced Cost (FP=$1, FN=$1) ---\n")

for (nm in names(all_results)) {
  
  t_bal <- suppressWarnings(
    tune_threshold(
      all_probs[[nm]],
      Val$y,
      range = seq(0.10, 0.80, 0.02),
      cfp = 1,
      cfn = 1
    )
  )
  
  r <- eval_at(all_probs[[nm]], Test$y, t_bal, cfp = 1, cfn = 1)
  
  cat(sprintf(
    "  %-18s t=%.2f | BalCost:%5d | Recall:%.4f | F1:%.4f\n",
    nm, t_bal, r$Cost, r$Rec, r$F1
  ))
  
  exp_list[[paste0(nm, "_Exp3")]] <-
    c(r, list(Experiment = "Exp3", Label = paste0(nm, "_BalCost")))
}

e3_orig <- sapply(names(all_results), function(m) all_results[[m]]$Cost)

e3_bal <- sapply(names(all_results), function(m) {
  
  t_b <- suppressWarnings(
    tune_threshold(
      all_probs[[m]],
      Val$y,
      range = seq(0.05, 0.80, 0.01),
      cfp = 1,
      cfn = 1
    )
  )
  
  eval_at(all_probs[[m]], Test$y, t_b, cfp = 1, cfn = 1)$Cost
})
par(mfrow=c(1,2), mar=c(9,5,4,2))
barplot(e3_orig[order(e3_orig)], col="steelblue4", las=2,
        main="Original Cost ($8/$50)", ylab="Total Cost ($)")
barplot(sort(e3_bal), col="plum4", las=2,
        main="Balanced Cost ($1/$1)", ylab="Total Cost (errors)")
par(mfrow=c(1,1), mar=c(5,4,4,2))

## ── EXP 4: Stronger weighting + deeper GBM ─────────────────────
cat("\n--- EXP 4: Strong Class Weighting (RF yes=6) + Deeper GBM (depth=5) ---\n")

set.seed(42)
rf_e4      <- randomForest(y ~ ., data=Train, ntree=500,
                           classwt=c("no"=1,"yes"=6), nodesize=5,
                           mtry=floor(sqrt(ncol(Train)-1)))
prob_rf_e4_val  <- predict(rf_e4, Val,  type="prob")[,2]
t_rf_e4         <- tune_threshold(prob_rf_e4_val, Val$y)
prob_rf_e4_test <- predict(rf_e4, Test, type="prob")[,2]
pred_rf_e4      <- factor(ifelse(prob_rf_e4_test > t_rf_e4,"yes","no"), levels=c("no","yes"))
res_rf_e4       <- get_metrics(Test$y, pred_rf_e4, prob_rf_e4_test)
cat(sprintf("  RF  wt=6 : Cost:%7d | Recall:%.4f | Missed:%5d | t=%.2f\n",
            res_rf_e4$Cost, res_rf_e4$Rec, res_rf_e4$Missed, t_rf_e4))
exp_list[["RF_Exp4"]] <- c(res_rf_e4, list(Experiment="Exp4", Label="RF_wt6"))

set.seed(42)
gbm_e4 <- gbm(y_num ~ . - y, data=Train_gbm, distribution="bernoulli",
              n.trees=1500, interaction.depth=5, shrinkage=0.01, verbose=FALSE)
prob_gbm_e4_val  <- predict(gbm_e4, Val_gbm,  n.trees=1500, type="response")
t_gbm_e4         <- tune_threshold(prob_gbm_e4_val, Val$y, seq(0.10,0.50,0.01))
prob_gbm_e4_test <- predict(gbm_e4, Test_gbm, n.trees=1500, type="response")
pred_gbm_e4      <- factor(ifelse(prob_gbm_e4_test > t_gbm_e4,"yes","no"), levels=c("no","yes"))
res_gbm_e4       <- get_metrics(Test$y, pred_gbm_e4, prob_gbm_e4_test)
cat(sprintf("  GBM depth=5: Cost:%7d | Recall:%.4f | Missed:%5d | t=%.2f\n",
            res_gbm_e4$Cost, res_gbm_e4$Rec, res_gbm_e4$Missed, t_gbm_e4))
exp_list[["GBM_Exp4"]] <- c(res_gbm_e4, list(Experiment="Exp4", Label="GBM_depth5"))

e4_names <- c("RF wt=3","RF wt=6","GBM depth=3","GBM depth=5")
e4_costs <- c(res_rf$Cost,    res_rf_e4$Cost,  res_gbm$Cost,    res_gbm_e4$Cost)
e4_rec   <- c(res_rf$Rec,     res_rf_e4$Rec,   res_gbm$Rec,     res_gbm_e4$Rec)
e4_miss  <- c(res_rf$Missed,  res_rf_e4$Missed,res_gbm$Missed,  res_gbm_e4$Missed)

par(mfrow=c(1,3), mar=c(8,5,4,1))
barplot(e4_costs, names.arg=e4_names, col=c("lightblue","steelblue4","lightgreen","forestgreen"),
        las=2, main="Exp 4: Cost", ylab="Total Cost ($)")
barplot(e4_rec,   names.arg=e4_names, col=c("lightblue","steelblue4","lightgreen","forestgreen"),
        las=2, main="Exp 4: Recall", ylab="Recall", ylim=c(0,1))
barplot(e4_miss,  names.arg=e4_names, col=c("salmon","firebrick","lightyellow","goldenrod"),
        las=2, main="Exp 4: Missed", ylab="Missed Subscribers")
par(mfrow=c(1,1), mar=c(5,4,4,2))

## ── EXP 5: Larger ANN (size=20, decay=0.005, maxit=400) ─────────
cat("\n--- EXP 5: ANN Complexity — size=20 vs size=10 ---\n")
cat("  NOTE: EXP5 uses identical dummyVars + train-fitted scaling as baseline ANN.\n")
set.seed(42)
ann_e5 <- nnet(
  tr_x, tr_y,
  size = 20,
  maxit = 400,
  decay = 0.005,
  softmax = TRUE,
  trace = FALSE,
  MaxNWts = 5000   # or 10000
)
prob_ann_e5_val  <- predict(ann_e5, va_x)[,2]
t_ann_e5         <- tune_threshold(prob_ann_e5_val, Val$y)
prob_ann_e5_test <- predict(ann_e5, te_x)[,2]
pred_ann_e5      <- factor(ifelse(prob_ann_e5_test > t_ann_e5,"yes","no"), levels=c("no","yes"))
res_ann_e5       <- get_metrics(Test$y, pred_ann_e5, prob_ann_e5_test)
cat(sprintf("  ANN size=10: Cost:%7d | AUC:%.4f | Recall:%.4f | Missed:%5d\n",
            res_ann$Cost,    res_ann$AUC,    res_ann$Rec,    res_ann$Missed))
cat(sprintf("  ANN size=20: Cost:%7d | AUC:%.4f | Recall:%.4f | Missed:%5d\n",
            res_ann_e5$Cost, res_ann_e5$AUC, res_ann_e5$Rec, res_ann_e5$Missed))
exp_list[["ANN_Exp5"]] <- c(res_ann_e5, list(Experiment="Exp5", Label="ANN_size20"))

e5_labels <- c("ANN size=10","ANN size=20")
e5_mat    <- rbind(c(res_ann$Cost,   res_ann_e5$Cost),
                   c(res_ann$AUC,    res_ann_e5$AUC),
                   c(res_ann$Rec,    res_ann_e5$Rec),
                   c(res_ann$Missed, res_ann_e5$Missed))
par(mfrow=c(2,2), mar=c(5,5,3,1))
for (j in 1:4) {
  mn <- c("Cost ($)","AUC","Recall","Missed Subscribers")[j]
  barplot(e5_mat[j,], names.arg=e5_labels,
          col=c("lightblue","steelblue4"), las=1,
          main=paste("Exp5 —", mn), ylab=mn)
}
par(mfrow=c(1,1), mar=c(5,4,4,2))

## =============================================================
## SECTION 9: EXPERIMENT SUMMARY TABLE
## =============================================================

cat("\n========== SECTION 9: EXPERIMENT SUMMARY ==========\n")

exp_df <- data.frame(
  Label  = sapply(exp_list, function(x) x$Label),
  Exp    = sapply(exp_list, function(x) x$Experiment),
  Cost   = sapply(exp_list, `[[`, "Cost"),
  Recall = sapply(exp_list, `[[`, "Rec"),
  F1     = sapply(exp_list, `[[`, "F1"),
  AUC    = sapply(exp_list, `[[`, "AUC"),
  Missed = sapply(exp_list, `[[`, "Missed"),
  row.names = NULL
)
exp_df <- exp_df[order(exp_df$Cost), ]

cat(rep("=", 82), sep=""); cat("\n")
cat(sprintf("%-24s %-5s %8s %7s %7s %7s %7s\n",
            "Label","Exp","Cost","Recall","F1","AUC","Missed"))
cat(rep("-", 82), sep=""); cat("\n")
for (i in seq_len(nrow(exp_df))) {
  tag <- if (i == 1) " << BEST" else ""
  cat(sprintf("%-24s %-5s %8d %7.4f %7.4f %7.4f %7d%s\n",
              exp_df$Label[i], exp_df$Exp[i], exp_df$Cost[i],
              exp_df$Recall[i], exp_df$F1[i], exp_df$AUC[i],
              exp_df$Missed[i], tag))
}
cat(rep("=", 82), sep=""); cat("\n")

par(mfrow=c(1,2), mar=c(10,5,4,2))
barplot(exp_df$Cost[1:10],   names.arg=exp_df$Label[1:10],
        col="steelblue4", las=2, main="Top-10 Experiments — Cost", ylab="Total Cost ($)")
barplot(exp_df$Missed[1:10], names.arg=exp_df$Label[1:10],
        col="firebrick",  las=2, main="Top-10 Experiments — Missed", ylab="Missed Subscribers")
par(mfrow=c(1,1), mar=c(5,4,4,2))

## =============================================================
## SECTION 10: FINAL SUMMARY
## =============================================================

cat("\n========== SECTION 10: FINAL SUMMARY ==========\n")
cat(rep("=", 78), sep=""); cat("\n")
cat("BASELINE MODELS (val-tuned threshold | Train→Val→Test pipeline):\n")
cat(rep("-", 78), sep=""); cat("\n")
cat(sprintf("%-18s %7s %8s %7s %7s %7s %5s %5s %7s\n",
            "Model","Cost","Accuracy","Recall","F1","AUC","FP","FN","Missed"))
for (i in seq_len(nrow(df))) {
  tag <- if (i == 1) " << BEST" else ""
  cat(sprintf("%-18s %7d %8.4f %7.4f %7.4f %7.4f %5d %5d %7d%s\n",
              df$Model[i], df$Cost[i], df$Accuracy[i],
              df$Recall[i], df$F1[i], df$AUC[i],
              df$FP[i], df$FN[i], df$Missed[i], tag))
}
cat(rep("=", 78), sep=""); cat("\n")
cat("KEY STATISTICS:\n")
cat(sprintf("  Best model                : %s\n",  df$Model[1]))
cat(sprintf("  Lowest cost               : $%d\n", df$Cost[1]))
cat(sprintf("  Fewest missed subscribers : %d  (model: %s)\n",
            min(df$Missed), df$Model[which.min(df$Missed)]))
cat(sprintf("  Highest AUC               : %.4f (model: %s)\n",
            max(df$AUC), df$Model[which.max(df$AUC)]))
cat(sprintf("  Highest recall            : %.4f (model: %s)\n",
            max(df$Recall), df$Model[which.max(df$Recall)]))
cat(sprintf("  Gini vs InfoGain winner   : %s (by cost)\n", winner))
cat(sprintf("  McNemar p-value           : %.2e (GBM vs RF)\n", mcn_result$p.value))
cat(sprintf("  Bootstrap cost saving     : $%.0f (GBM vs RF, n=1000)\n",
            mean(boot_rf) - mean(boot_gbm)))
cat(sprintf("  PCA 90%% variance         : %d / %d components\n", n_90, ncol(tr_x)))
cat(sprintf("  Top GBM feature           : %s (%.1f%% influence)\n",
            tail(gbm_ord,1)$var, tail(gbm_ord,1)$rel.inf))
cat("PIPELINE NOTE: Threshold tuned on Validation set (no test leakage).\n")
cat("               ANN uses proper one-hot encoding via caret::dummyVars.\n")
cat("               Scaling fitted on Train only, applied to Val & Test.\n")
cat(rep("=", 78), sep=""); cat("\n")
cat("\n=== ALL SECTIONS COMPLETE ===\n")