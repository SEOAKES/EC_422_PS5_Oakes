library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

mean(y_train)

# Mean of the training sample: 0.0025, or 0.25% increase in the unemployment rate per month.

mean(y_val)

# Mean of the validation sample: -0.005, or a 0.5% decrease in the unemployment rate per month.
# The means of these numbers are pretty close to zero. This means that over each sample, the change in the unemployment rate per month on average is not very high. Which makes sense! Well, I guess we don't know exactly if it's super high. There could be large positive and negative swings that balance each other out, which is unlikely.

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# The value of lambda chosen for the lasso method is 0.0126, and the lambda chosen for the ridge model is 0.2868.
# When lambda is very small, the parameters are not penalized much, and the closer you get to zero, the closer to regular OLS estimates your parameter estimates will be. Since regular OLS estimates can struggle with accuracy without shrinkage, as lambda estimates get smaller, the validation RMSE climbs.
# When lambda is very large, the parameters are heavily penalized and strongly shrunk towards zero. At some point, they're penalized so much that they essentially become zero, which is why at a certain point (seen most clearly with the lasso model), the validations RMSE plateaus---any more shrinkage leads to about the same RMSE.
# Each end of the plot forecasts poorly because penalizing the parameter estimates too much means even the useful parameters might be biased down to zero too much to really forecast accurately, and not penalizing enough means that the parameter estimates are too close to OLS and may be fitting a lot of noise in the data.

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

# Of the 121 series, the lasso keeps 19.
# Five series with the largest parameters in absolute value terms: All Employees: Trade, Transportation, and Utilities (USTPU), All Employees: Nondurable goods(NDMANEMP), IP: Materials (IPMAT), Housing Starts, West (HOUSTW), and CPI: Services (CUSR0000SAS).
# The signs of these parameters do match what I would expect to see when using these data to forecast next month's change in the unemployment rate. As the number of employees in certain industries, or the amount of industrial production, or the amount of housing starts increases, one would expect the unemployment rate to decrease, since these all signify job opportunities and economic growth. The CPI being positively correlated with the unemployment rate makes sense too; as prices increase, the economy becomes a little more strained and unemployment tends to go up.
# However, UNRATE itself is not among the parameters. This does not surprise me; it was likely highly correlated with one of the kept series and dropped randomly with many other correlated series.

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

saveRDS(unrate_results, "results/unrate_results.rds")

# There are 360 forecasts for each model in the horse race, totaling to 1080 forecasts made.
# The model that forecasts the best, according to both the RMSE and MAE, is the lasso model. Relative to the AR(1) model, it reduces the RMSE by (0.136-0.152)/0.152  = -0.1053 or 10.53%.

forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# since the p-value is approximately equal to 0.0002, we reject the null hypothesis of equal forecast accuracy between the AR(1) and lasso models at the 1% level, meaning the lasso model is significantly more accurate than the AR(1) model.

ggplot(tibble(date = fm_u$date[origins], n_kept), aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of Series Kept When Forecasting with the Lasso Model, 1990-2019",
       x = "Date", y = "Number of Series") +
  scale_y_continuous(breaks = seq(15, 25, by = 1)) +
  theme_minimal()

# The lasso does not keep the same number of series in each training sample. This means that the lasso's choice of predictors is not very stable. The number of chosen series ranges from 15 to 24, and different time periods seem to be connected to the number of kept series.

penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

saveRDS(penalized_race("UNRATE"), "results/penalized_race_UNRATE.rds")
saveRDS(penalized_race("HOUST"), "results/penalized_race_HOUST.rds")

# For housing starts, the lasso model performs significantly better than the ridge model. The reason why the ridge model does so much worse here than it did for employment because the log level of housing starts is best predicted using the previous month's value of the target variable. This is some serious persistence... At any rate, the lasso model performs well in a sparse world, where there are very few parameters that matter and the rest should be dropped to zero. This is the case here, especially because one variable matters way more than the rest. With the ridge model, every data set from FRED-MD is being kept, just shrunk down, but that's not what this case needs. Similarly, an AR(1) model only predicts using the most recent lag of the target variable to predict the target variable in the next period, which is exactly what seems to work here.

