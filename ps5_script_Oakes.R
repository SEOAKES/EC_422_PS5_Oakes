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

