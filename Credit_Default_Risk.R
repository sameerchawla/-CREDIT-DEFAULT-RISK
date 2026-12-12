# =====================================================================
# Credit Card Default Risk: econometric, ML and scorecard models
# Author: Sameer Chawla (MSc Economics, GIPE Pune)
# Data  : UCI "Default of Credit Card Clients" (Yeh & Lien, 2009)
# Run   : set the working directory to this folder, then
#         source("Credit_Default_Risk.R", echo = TRUE)
# Output: credit_output/*.csv  and  output/figures/*.png
# =====================================================================

# 0. Packages (install BEFORE loading) --------------------------------
packages <- c("readxl", "lmtest", "sandwich", "car", "marginaleffects",
              "rpart", "ranger", "pROC", "yardstick")
missing <- setdiff(packages, rownames(installed.packages()))
if (length(missing)) install.packages(missing, repos = "https://cloud.r-project.org")
invisible(lapply(packages, library, character.only = TRUE))

dir.create("credit_output", showWarnings = FALSE)
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)

# Helper: draw a plot straight into a PNG file (and nothing else)
save_plot <- function(file, code, width = 900, height = 650) {
  png(file.path("output/figures", file), width = width, height = height, res = 120)
  on.exit(dev.off())
  force(code)
}

set.seed(42)

# 1. Data --------------------------------------------------------------
url <- "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
z <- tempfile(fileext = ".zip")
download.file(url, z, mode = "wb")
files <- unzip(z, exdir = tempdir())
data_file <- files[grepl("\\.xls$", files, ignore.case = TRUE)][1]
raw <- as.data.frame(readxl::read_excel(data_file, skip = 1))
stopifnot(nrow(raw) == 30000, ncol(raw) == 25, !anyNA(raw))
print(dim(raw)); print(head(raw))

# 2. Feature engineering ----------------------------------------------
bills    <- as.matrix(raw[paste0("BILL_AMT", 1:6)])
payments <- as.matrix(raw[paste0("PAY_AMT", 1:6)])
delays   <- as.matrix(raw[c("PAY_0", paste0("PAY_", 2:6))])
stopifnot(all(raw$LIMIT_BAL > 0))

d <- data.frame(ID = raw$ID, default = raw[["default payment next month"]],
                limit = raw$LIMIT_BAL, balance = bills[, 1])
d$utilisation <- d$balance / d$limit
d$avg_util    <- rowMeans(bills) / d$limit
prior <- rowSums(pmax(bills[, 2:6], 0))
d$repay_ratio    <- ifelse(prior > 0, rowSums(payments[, 1:5]) / pmax(prior, 1), 0)
d$no_prior_bill  <- as.integer(prior == 0)
d$delay_count    <- rowSums(delays > 0)
d$max_delay      <- apply(pmax(delays, 0), 1, max)
d$recent_delay   <- pmax(raw$PAY_0, 0)
d$balance_change <- (bills[, 1] - bills[, 6]) / d$limit
d$payment_vol    <- apply(payments, 1, sd) / d$limit

vars <- c("utilisation", "avg_util", "repay_ratio", "no_prior_bill", "delay_count",
          "max_delay", "recent_delay", "balance_change", "payment_vol", "limit")
f <- reformulate(vars, response = "default")
print(summary(d)); print(table(d$default)); print(mean(d$default))

# 3. Stratified 70/15/15 split ----------------------------------------
train_id <- unlist(lapply(split(seq_len(nrow(d)), d$default),
                          function(i) sample(i, floor(.7 * length(i)))))
rest   <- setdiff(seq_len(nrow(d)), train_id)
val_id <- unlist(lapply(split(rest, d$default[rest]),
                        function(i) sample(i, floor(length(i) / 2))))
train <- d[train_id, ]; valid <- d[val_id, ]; test <- d[setdiff(rest, val_id), ]
print(sapply(list(train, valid, test), nrow))

# 4. Exploratory charts ------------------------------------------------
save_plot("01_eda_panels.png", {
  par(mfrow = c(2, 2))
  barplot(table(train$default), names.arg = c("Repaid", "Default"),
          col = c("steelblue", "tomato"), main = "Training outcomes")
  barplot(tapply(train$default, train$delay_count, mean), col = "steelblue",
          main = "Default rate by delay count", xlab = "Months delayed")
  boxplot(utilisation ~ default, train, outline = FALSE, col = c("skyblue", "salmon"),
          main = "Credit utilisation")
  hist(train$limit, breaks = 30, col = "steelblue", main = "Credit limit", xlab = "NT dollars")
  par(mfrow = c(1, 1))
})
print(round(cor(train[vars]), 2))

# 5. Econometric models ------------------------------------------------
lpm     <- lm(f, data = train)
logit   <- glm(f, data = train, family = binomial("logit"))
probit  <- glm(f, data = train, family = binomial("probit"))
logit_int <- update(logit, . ~ . + utilisation:delay_count)
for (m in list(lpm, logit, probit, logit_int))
  print(lmtest::coeftest(m, vcov. = sandwich::vcovHC(m, type = "HC1")))

print(exp(cbind(OddsRatio = coef(logit), confint.default(logit))))
print(marginaleffects::avg_slopes(logit, variables = c("utilisation", "avg_util",
                                                       "repay_ratio", "balance_change")))
print(marginaleffects::avg_comparisons(logit, variables = list(delay_count = 1),
                                       newdata = subset(train, delay_count < 6)))
print(car::vif(logit)); print(anova(logit, logit_int, test = "Chisq"))
print(AIC(logit, probit, logit_int)); print(BIC(logit, probit, logit_int))

# 6. Machine learning: tree (CV) and random forest (OOB tuning) -------
tr <- train; tr$default <- factor(tr$default, levels = 0:1)
tree <- rpart::rpart(f, data = tr, method = "class",
                     control = rpart::rpart.control(cp = .001, xval = 5))
printcp <- tree$cptable; print(printcp)
tree <- rpart::prune(tree, cp = printcp[which.min(printcp[, "xerror"]), "CP"])
if (nrow(tree$frame) > 1) {
  save_plot("02_decision_tree.png", {
    plot(tree, uniform = TRUE, margin = .1)
    text(tree, use.n = TRUE, cex = .9)
  })
}

rf_models <- lapply(c(3, 5, 7), function(k)
  ranger::ranger(f, data = tr, probability = TRUE, num.trees = 300, mtry = k,
                 importance = "permutation", seed = 42))
oob <- sapply(rf_models, function(m) m$prediction.error)
print(data.frame(mtry = c(3, 5, 7), OOB_Brier = oob))
rf <- rf_models[[which.min(oob)]]

save_plot("03_rf_importance.png", {
  par(mar = c(4, 9, 3, 1))                      # wide left margin so labels are not cut
  barplot(sort(rf$variable.importance), horiz = TRUE, las = 1, cex.names = .8,
          col = "grey70", main = "RF permutation importance")
})

# 7. WoE and IV (bins from training data only) ------------------------
woe_train <- data.frame(default = train$default)
woe_valid <- data.frame(default = valid$default)
woe_test  <- data.frame(default = test$default)
bin_tables <- list()
iv <- setNames(numeric(length(vars)), vars)
for (v in vars) {
  breaks <- c(-Inf, sort(unique(quantile(train[[v]], c(.2, .4, .6, .8), names = FALSE))), Inf)
  bin <- cut(train[[v]], breaks, labels = FALSE)
  counts <- table(factor(bin, levels = seq_len(length(breaks) - 1)),
                  factor(train$default, levels = 0:1)) + .5
  good <- counts[, 1] / sum(counts[, 1]); bad <- counts[, 2] / sum(counts[, 2])
  w <- log(good / bad); iv[v] <- sum((good - bad) * w)
  bin_tables[[v]] <- data.frame(Variable = v, Lower = head(breaks, -1),
                                Upper = tail(breaks, -1), WoE = w)
  woe_train[[v]] <- w[bin]
  woe_valid[[v]] <- w[cut(valid[[v]], breaks, labels = FALSE)]
  woe_test[[v]]  <- w[cut(test[[v]],  breaks, labels = FALSE)]
}
print(sort(iv, decreasing = TRUE))
scorecard <- glm(f, data = woe_train, family = binomial())
print(summary(scorecard))

base_points <- 600 - 20 / log(2) * (log(20) + coef(scorecard)[1])
pts <- do.call(rbind, bin_tables)
pts$Points <- -20 / log(2) * coef(scorecard)[pts$Variable] * pts$WoE
print(base_points); print(pts)

# 8. Predictions; model and threshold chosen on VALIDATION only -------
predict_all <- function(new, woe) data.frame(
  Logit       = predict(logit, new, type = "response"),
  Probit      = predict(probit, new, type = "response"),
  Interaction = predict(logit_int, new, type = "response"),
  Tree        = predict(tree, new, type = "prob")[, "1"],
  RF          = predict(rf, data = new)$predictions[, "1"],
  Scorecard   = predict(scorecard, woe, type = "response"))
pv <- predict_all(valid, woe_valid); pt <- predict_all(test, woe_test)

thresholds <- seq(.05, .80, by = .01)
cost <- function(y, p, t, fp_cost = 2000, fn_cost = 20000)
  fp_cost * sum(y == 0 & p >= t) + fn_cost * sum(y == 1 & p < t)
cutoffs <- sapply(pv, function(p)
  thresholds[which.min(sapply(thresholds, function(t) cost(valid$default, p, t)))])
vcost <- sapply(names(pv), function(n) cost(valid$default, pv[[n]], cutoffs[n]))
champion <- names(pv)[which.min(vcost)]
print(data.frame(Model = names(pv), Threshold = cutoffs, Validation_cost = vcost))
print(champion)

# 9. Untouched TEST metrics (positive class = default) ----------------
metrics <- function(y, p, t) {
  pred <- p >= t; tp <- sum(pred & y == 1); fp <- sum(pred & y == 0)
  tn <- sum(!pred & y == 0); fn <- sum(!pred & y == 1)
  roc <- pROC::roc(y, p, levels = c(0, 1), direction = "<", quiet = TRUE)
  auc <- as.numeric(pROC::auc(roc))
  c(Accuracy = (tp + tn) / length(y), Precision = tp / max(tp + fp, 1),
    Recall = tp / (tp + fn), Specificity = tn / (tn + fp), F1 = 2 * tp / max(2 * tp + fp + fn, 1),
    AUC = auc,
    PR_AUC = yardstick::pr_auc_vec(factor(y, levels = 0:1), p, event_level = "second"),
    KS = max(abs(roc$sensitivities + roc$specificities - 1)), Gini = 2 * auc - 1,
    Brier = mean((p - y)^2), Cost = cost(y, p, t))
}
results <- t(sapply(names(pt), function(n) metrics(test$default, pt[[n]], cutoffs[n])))
print(c(LPM_test_RMSE = sqrt(mean((predict(lpm, test) - test$default)^2))))
print(round(results, 4)); print(c(Majority_baseline = mean(test$default == 0)))

p <- pt[[champion]]
print(table(Actual = test$default, Predicted = as.integer(p >= cutoffs[champion])))

# ROC (drawn by hand so the axes run cleanly from 0 to 1)
roc_obj <- pROC::roc(test$default, p, direction = "<", quiet = TRUE)
fpr <- 1 - roc_obj$specificities; tpr <- roc_obj$sensitivities
o <- order(fpr, tpr)
save_plot("04_roc_rf.png", {
  plot(fpr[o], tpr[o], type = "l", lwd = 2, col = "steelblue", xlim = c(0, 1), ylim = c(0, 1),
       xlab = "1 - Specificity (false positive rate)", ylab = "Sensitivity (true positive rate)",
       main = paste("ROC -", champion))
  abline(0, 1, lty = 2, col = "grey50")
  legend("bottomright", bty = "n",
         legend = sprintf("AUC = %.3f", as.numeric(pROC::auc(roc_obj))))
})

# Calibration
cal <- aggregate(cbind(Predicted = p, Observed = test$default),
                 list(Band = cut(p, seq(0, 1, .1), include.lowest = TRUE)), mean)
print(cal)
save_plot("05_calibration.png", {
  plot(cal$Predicted, cal$Observed, xlim = c(0, 1), ylim = c(0, 1), pch = 19, cex = 1.2,
       xlab = "Predicted default probability", ylab = "Observed default rate",
       main = paste("Test calibration -", champion))
  abline(0, 1, lty = 2)
})

# 10. Credit score (20 PDO, 600 at 20:1 good odds) and risk bands -----
p_score <- pmin(pmax(pt$Scorecard, 1e-6), 1 - 1e-6)
test$Score <- 600 + 20 / log(2) * log((1 - p_score) / p_score / 20)
test$PD <- p
test$Risk <- cut(p, c(0, .10, .25, .50, 1),
                 labels = c("Low", "Moderate", "High", "Very high"),
                 include.lowest = TRUE, right = FALSE)
test$Risk[p == 1] <- "Very high"
print(summary(test$Score)); print(table(test$Risk))

# 11. Expected loss scenarios (LGD and CCF are ASSUMED) ---------------
exposure <- pmax(test$balance, 0); undrawn <- pmax(test$limit - exposure, 0)
scenarios <- data.frame(Scenario = c("Optimistic", "Baseline", "Adverse"),
                        LGD = c(.3, .5, .7), CCF = c(.25, .5, .75))
scenarios$EL <- sapply(1:3, function(i)
  sum(p * scenarios$LGD[i] * (exposure + scenarios$CCF[i] * undrawn)))
test$EAD <- exposure + .5 * undrawn; test$EL <- p * .5 * test$EAD
segments <- aggregate(cbind(Customers = 1 + 0 * p, PD = p, Defaults = test$default,
                            EAD = test$EAD, EL = test$EL), list(Risk = test$Risk), sum)
segments$Mean_PD <- segments$PD / segments$Customers
segments$Observed_rate <- segments$Defaults / segments$Customers
print(segments); print(scenarios); print(head(test[c("ID", "PD", "Score", "Risk", "EAD", "EL")]))

save_plot("06_expected_loss.png", {
  barplot(segments$EL / 1e6, names.arg = segments$Risk, col = "steelblue",
          main = "Baseline expected loss by risk grade", ylab = "NT$ million")
})

# 12. EXTRA: sensitivity of the result to the assumed cost ratio ------
# False-positive cost fixed at 2,000; false-negative cost = ratio x 2,000.
# Threshold re-chosen on validation for every ratio; cost measured on test.
sens <- do.call(rbind, lapply(c(2, 5, 10, 20), function(r) {
  fn_cost <- 2000 * r
  data.frame(Ratio = paste0(r, ":1"), t(sapply(names(pv), function(n) {
    tt <- thresholds[which.min(sapply(thresholds, function(t)
      cost(valid$default, pv[[n]], t, 2000, fn_cost)))]
    cost(test$default, pt[[n]], tt, 2000, fn_cost) / 1e6
  })),
  Flag_all = 2000 * sum(test$default == 0) / 1e6,
  Approve_all = fn_cost * sum(test$default == 1) / 1e6)
}))
cat("\nTest cost (NT$ million) by assumed FN:FP cost ratio\n")
print(round(sens, 2))

# 13. Save tables ------------------------------------------------------
write.csv(pts, "credit_output/scorecard_points.csv", row.names = FALSE)
write.csv(results, "credit_output/model_metrics.csv")
write.csv(test, "credit_output/test_customers.csv", row.names = FALSE)
write.csv(segments, "credit_output/risk_segments.csv", row.names = FALSE)
write.csv(scenarios, "credit_output/loss_scenarios.csv", row.names = FALSE)
write.csv(sens, "credit_output/cost_ratio_sensitivity.csv", row.names = FALSE)

sessionInfo()
