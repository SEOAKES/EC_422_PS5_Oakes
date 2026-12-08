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

unrate_results <- saveRDS(unrate_results, "results/unrate_results.rds")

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

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

ggplot(data = elec, mapping = aes(Temp, Peak)) +
geom_point() +
  labs(title = "Peak Daily Temperature against Daily Peak Electricity Demand",
       subtitle = "Victoria, Australia (Jan 2012 to December 2014)",
       y = "Daily peak half-hourly demand (in gigawatts)",
       x = "Daily max temperature (in degrees Celsius)") +
  theme_minimal()

# The relationship between temperature and electricity demand seems to be quadratic; small changes in temperature result in larger changes in electricity demand. This is true whether the temperature increase or decreases.
# This scatter plot is shaped this way because when temperature get extreme in either direction, people tend to use more electricity, either to cool down or heat up their homes. 

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

# The above code tries 12 combinations of tuning parameters to find the best parameters for the boosting model.
# The chosen parameter combination is a depth of 2, a learning rate of 0.3, and 100 trees. Deeper trees tended to do worse than shallow ones.

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

elec_fc <- saveRDS(elec_fc, "results/elect_fc.rds")

# Model ranks: 1 = boosting, 2 = quadratic, 3 = forest, 4 = linear, 5 = seasonal random walk
# Compared to what we found for total daily demand in class, this is a little different... though I'll need to check. I believe quadratic was the best in that case, followed by boosting.

max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# For the days in 2014 where the peak daily electricity demand was higher than the 2012-2013 peak (which was 8.90 GW), the boosting model and forest model were unable to forecast those days well. In comparison, the regression with Temperature squared was able to forecast for these days demand peaks that were higher than the actual peak. This is because models that use trees, like the boosting and forest models, forecast using the average of the training values of y. As a result, any value tha might end up higher or lower than any of the existing y values of the past will not be able to be forecast as well. If you want to ensure your power grid doesn't fail when electricity demand gets too high, a grid operator would be better off using the Temperature squared model.

features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

elec_fc2 <- saveRDS(elec_fc2, "results/elect_fc2.rds")

# The temperature lag helps both models reduce their errors, but it helps the quadratic model more and makes it the most accurate overall. This really shows that choosing a model that includes better and more predictive features is much more helpful than the fancier model with more sophisticated structure.

ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

# At h = 3, the predictor that works best is the logit model using the change in the unemployment rate over the last three months.
# At h= 12, the predictor that works best is the logit model using the term spread. Neither model beats the benchmark at both horizons. 
# As for why the best predictor would change at a different horizon... well, we know that the term spread is a pretty good recession indicator about a year or two down the line. As for the unemployment rate, that spiking might be a more direct indicator of the state of the economy---it hits faster and therefore is a better indicator of what the economy might look like in a shorter time horizon of three months.

# The random forest performs better than the logit term spread model when h = 3, but performs the worst out of all the models at the 12 month horizon. A flexible machine learning model might struggle here because there are few recessions, and as a result, the model doesn't have much data to work with to determine the conditions for a recession and therefore might end up fitting the forecasting model too closely to the data for actual recessions.

rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# The forecast probability of a recession occurring tends to spike once a recession is already under way, which makes it a not very effective tool to use when trying to forecast and prevent recessions. A policymaker needs to find some other way to forecast recessions that aren't this specific model.

roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

# This indicates that the forecasts are not calibrated very well. The forecasts are too high in the (0, 0.1], (0.1, 0.2], (0.4, 1] bins. The forecasts were too low in the (0.2, 0.4] bin.

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

# When the TPR = 0.491, it means that when the three-month unemployment logit model predicts that there is greater than 25% chance of a recession in the next three months, there ends up being a recession 49.1% of the time.
# When the FPR = 0.0582, it means that when the model predicts that there is a greater than 25% there will be a recession, there isn't actually a recession 5.82% of the time. 
# If a missed recession is much more costly for the manufacturer than a false alarm, they should lower their current 25% threshold. Currently, the false positive rate isn't very high, but the true positive rate isn't above 50%. If the manufacturer really wants to make sure they catch those true positives as often as possible, they should lower their standards for when to cut back production. Then, they will be able to catch recessions in cases where the model is less certain of a recession but it ends up happening anyway.

