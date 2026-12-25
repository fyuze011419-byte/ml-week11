# ===========================================================================
# ANN 延伸練習（案例二）｜糖尿病病程進展預測（連續型 Y）
# 比較 Linear Regression 與單隱藏層 ANN 的樣本外預測表現
# 資料：scikit-learn load_diabetes(scaled = FALSE)；Efron et al. (2004)
# 頁碼對應簡報〈02_糖尿病病程進展〉
# 執行方式：把工作目錄設為本資料夾後，執行整支程式。套件：nnet
# 注意：僅供課程練習，progression 是病程指標，不是糖尿病機率。
# ===========================================================================

library(nnet)

dat <- read.csv("C:/Users/USER/Downloads/ML Week11/ann-practice/02-diabetes/diabetes_progression.csv")
xvars <- c("age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6")
stopifnot(all(c(xvars, "progression") %in% names(dat)), !anyNA(dat))

out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE)

# ---- TODO 1：探索 Y 的分布與 BMI 散點圖（p.6）----
cat("筆數：", nrow(dat), "\n")
print(summary(dat$progression))
skew <- mean((dat$progression - mean(dat$progression))^3) / sd(dat$progression)^3
cat("Y 的偏態係數：", round(skew, 3), "\n")
cat("BMI 與 Y 的相關係數：", round(cor(dat$bmi, dat$progression), 3), "\n")

png(file.path(out_dir, "fig1_eda.png"), width = 1500, height = 750, res = 140)
par(mfrow = c(1, 2))
hist(dat$progression, breaks = 20, col = "#CFE8EB", border = "white",
     main = "Distribution of progression", xlab = "progression")
plot(dat$bmi, dat$progression, pch = 19, cex = 0.6, col = "#2D7185",
     main = "BMI vs progression", xlab = "BMI", ylab = "progression")
abline(lm(progression ~ bmi, data = dat), col = "#D06F64", lwd = 2)
dev.off()

# ---- 切割資料：Train 60% / Validation 20% / Test 20%（p.9）----
set.seed(20261025)
n <- nrow(dat)
idx <- sample(n)
n_train <- floor(0.6 * n)
n_valid <- floor(0.2 * n)
train_id <- idx[1:n_train]
valid_id <- idx[(n_train + 1):(n_train + n_valid)]
test_id  <- idx[(n_train + n_valid + 1):n]
cat("Train:", length(train_id), " Validation:", length(valid_id),
    " Test:", length(test_id), "\n")

# ---- TODO 2：只用訓練集估計 X 與 Y 的縮放參數（p.10）----
x_mean <- sapply(dat[train_id, xvars], mean)
x_sd   <- sapply(dat[train_id, xvars], sd)
y_mean <- mean(dat$progression[train_id])
y_sd   <- sd(dat$progression[train_id])

z <- as.data.frame(scale(dat[, xvars], center = x_mean, scale = x_sd))
z$y <- dat$progression                          # 線性迴歸用原始量尺
z_nn <- z
z_nn$y <- (dat$progression - y_mean) / y_sd     # ANN 用標準化的 Y

rmse <- function(y, p) sqrt(mean((y - p)^2))
mae  <- function(y, p) mean(abs(y - p))
r2   <- function(y, p) 1 - sum((y - p)^2) / sum((y - mean(y))^2)

fit_ann <- function(data, size) {
  set.seed(20261025)
  nnet(y ~ ., data = data, size = size, linout = TRUE,
       decay = 0.01, maxit = 900, trace = FALSE)
}
pred_ann <- function(model, newdata) {          # 預測後還原成原始量尺
  as.numeric(predict(model, newdata = newdata)) * y_sd + y_mean
}

# ---- TODO 3：用 Validation RMSE 比較三個 size（p.11–13）----
y_train <- dat$progression[train_id]
y_valid <- dat$progression[valid_id]

model_lm <- lm(y ~ ., data = z[train_id, ])
valid_table <- data.frame(
  Model = "Linear Regression", Size = NA,
  Train_RMSE = rmse(y_train, predict(model_lm, z[train_id, ])),
  Validation_RMSE = rmse(y_valid, predict(model_lm, z[valid_id, ])))

for (s in c(3, 6, 10)) {
  m <- fit_ann(z_nn[train_id, ], s)
  valid_table <- rbind(valid_table, data.frame(
    Model = paste0("ANN-", s), Size = s,
    Train_RMSE = rmse(y_train, pred_ann(m, z_nn[train_id, ])),
    Validation_RMSE = rmse(y_valid, pred_ann(m, z_nn[valid_id, ]))))
}
cat("\n=== Validation 選模表 ===\n")
print(valid_table, digits = 4)
write.csv(valid_table, file.path(out_dir, "validation_table.csv"), row.names = FALSE)

# ---- TODO 4：選定 size（只看 Validation，不看 Test）----
ann_rows <- valid_table[!is.na(valid_table$Size), ]
best_size <- ann_rows$Size[which.min(ann_rows$Validation_RMSE)]
cat("選出的 size：", best_size, "\n")

# ---- TODO 5：Train + Validation 合併，重新估計最終模型（p.14）----
tv_id <- c(train_id, valid_id)
final_lm  <- lm(y ~ ., data = z[tv_id, ])
final_ann <- fit_ann(z_nn[tv_id, ], best_size)

# ---- TODO 6：Test 只評估一次（p.15）----
y_test <- dat$progression[test_id]
p_lm  <- as.numeric(predict(final_lm, z[test_id, ]))
p_ann <- pred_ann(final_ann, z_nn[test_id, ])
p_base <- rep(mean(dat$progression[tv_id]), length(y_test))   # 基準：全部猜平均

test_table <- data.frame(
  Model = c("Baseline (mean)", "Linear Regression", paste0("ANN-", best_size)),
  RMSE = c(rmse(y_test, p_base), rmse(y_test, p_lm), rmse(y_test, p_ann)),
  MAE  = c(mae(y_test, p_base),  mae(y_test, p_lm),  mae(y_test, p_ann)),
  R2   = c(r2(y_test, p_base),   r2(y_test, p_lm),   r2(y_test, p_ann)))
cat("\n=== Test 模型比較 ===\n")
print(test_table, digits = 4)
write.csv(test_table, file.path(out_dir, "test_comparison.csv"), row.names = FALSE)
write.csv(data.frame(sample_id = dat$sample_id[test_id], Observed = y_test,
                     Pred_LM = p_lm, Pred_ANN = p_ann),
          file.path(out_dir, "test_predictions.csv"), row.names = FALSE)

# ---- TODO 7：兩種圖，兩個模型用相同座標範圍（p.16）----
ann_name <- paste0("ANN (size = ", best_size, ")")
lim <- range(y_test, p_lm, p_ann)
png(file.path(out_dir, "fig2_observed_vs_predicted.png"), width = 1500, height = 780, res = 140)
par(mfrow = c(1, 2))
plot(y_test, p_lm, xlim = lim, ylim = lim, pch = 19, col = "#2D7185",
     main = "Linear Regression", xlab = "Observed Y", ylab = "Predicted Y")
abline(0, 1, lty = 2)
plot(y_test, p_ann, xlim = lim, ylim = lim, pch = 19, col = "#D06F64",
     main = ann_name, xlab = "Observed Y", ylab = "Predicted Y")
abline(0, 1, lty = 2)
dev.off()

xl <- range(p_lm, p_ann)
yl <- range(y_test - p_lm, y_test - p_ann)
png(file.path(out_dir, "fig3_residual_vs_fitted.png"), width = 1500, height = 780, res = 140)
par(mfrow = c(1, 2))
plot(p_lm, y_test - p_lm, xlim = xl, ylim = yl, pch = 19, col = "#2D7185",
     main = "Linear Regression", xlab = "Predicted Y", ylab = "Residual")
abline(h = 0, lty = 2)
plot(p_ann, y_test - p_ann, xlim = xl, ylim = yl, pch = 19, col = "#D06F64",
     main = ann_name, xlab = "Predicted Y", ylab = "Residual")
abline(h = 0, lty = 2)
dev.off()

cat("\n完成，結果存在 results 資料夾。\n")
