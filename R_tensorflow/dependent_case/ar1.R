rm(list = ls())
library(keras)
library(tensorflow)
library(ggplot2)
library(mvtnorm) 
use_condaenv("tf_gpu")

X <- matrix(arima.sim(n = 1000, list(ar = c(0.6))), ncol = 1)

Fx <- keras_model_sequential() %>%
  layer_dense(units = 100, activation = "tanh", input_shape = c(1), kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 1  , activation = "sigmoid", kernel_constraint = constraint_nonneg())
set_weights(Fx, lapply(get_weights(Fx), abs))

rho_unconstrained <- tf$Variable(0.5, dtype = tf$float32)

create_ar1_cov <- function(n, rho) {
  i <- tf$range(0L, n)
  j <- tf$range(0L, n)
  I <- tf$reshape(i, shape = c(-1L, 1L))
  J <- tf$reshape(j, shape = c(1L, -1L))
  dists <- tf$abs(I - J)  # |i - j|
  cov_mat <- tf$pow(rho, tf$cast(dists, tf$float32))  # rho^{|i-j|}
 return(cov_mat)
}

custom_loss <- function(X) {
  X_tensor <- tf$reshape(tf$convert_to_tensor(X[, drop = FALSE], dtype = tf$float32), shape = c(as.integer(length(X)), 1L))
  with(tf$GradientTape(persistent = TRUE) %as% tape, {
    tape$watch(X_tensor)
    cdf <- Fx(X_tensor, training = TRUE)
    z <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf - 1.0)
  })
  grads <- tape$gradient(z, X_tensor)
  rho <- tf$tanh(rho_unconstrained)
  cov_mat <- create_ar1_cov(as.numeric(X_tensor$shape[1]), rho = rho)
  L <- tf$linalg$cholesky(cov_mat)
  sol <- tf$linalg$triangular_solve(L, z)
  quad_term <- tf$reduce_sum(tf$square(sol))
  logdet <- 2 * tf$reduce_sum(tf$math$log(tf$linalg$diag_part(L)))
  llh <- -0.5 * (quad_term + logdet + as.numeric(tf$shape(X_tensor)[1]) * tf$math$log(2 * pi))
  loss <- -llh - tf$reduce_sum(log(grads))
  return(loss)  
}

optimizer <- optimizer_adam(lr = 0.1)
epochs <- 2000

loss_history <- numeric(epochs)
rho_vec <- numeric(epochs)


for (epoch in 1:epochs) {
  with(tf$GradientTape() %as% tape, {
    loss_value <- custom_loss(X)
  })
  trainable_vars <- c(Fx$trainable_variables, rho_unconstrained)
  grads <- tape$gradient(loss_value, trainable_vars)
  
  optimizer$apply_gradients(purrr::transpose(list(grads, trainable_vars)))
  loss_history[epoch] <- as.numeric(loss_value)
  rho_vec[epoch] <- as.numeric( tf$tanh(rho_unconstrained))
  
  if (epoch %% 100 == 0) {
    cat(sprintf("Epoch %d: loss = %.5f, curr_rho = %.5f \n", epoch, loss_history[epoch], as.numeric( tf$tanh(rho_unconstrained)) ))
  
    }
}  


x_sorted <- sort(X[, 1])
x_tensor <- tf$reshape(tf$convert_to_tensor(x_sorted, dtype = tf$float32), shape = c(length(x_sorted), 1L))
cdf_pred <- Fx(x_tensor, training = FALSE)
cdf_pred_np <- as.numeric(cdf_pred)


ecdf_vals <- ecdf(X)(x_sorted)


df <- data.frame(
  x = x_sorted,
  CDF_predicted = cdf_pred_np,
  CDF_empirical = ecdf_vals
)


ggplot(df, aes(x = x)) +
  geom_line(aes(y = CDF_predicted, color = "Estimated CDF"), linewidth = 1) +
  geom_line(aes(y = CDF_empirical, color = "Empirical CDF"), linewidth = 1, linetype = "dashed") +
  labs(
    title = "Estimated CDF vs Empirical CDF",
    x = "x",
    y = "CDF",
    color = ""
  ) +
  scale_color_manual(values = c("Estimated CDF" = "blue", "Empirical CDF" = "red")) +
  theme_minimal()

X_tensor <- tf$reshape(tf$convert_to_tensor(X[, drop = FALSE], dtype = tf$float32), shape = c(as.integer(length(X)), 1L))
with(tf$GradientTape(persistent = TRUE) %as% tape, {
  tape$watch(X_tensor)
  cdf <- Fx(X_tensor, training = TRUE)
})
grads <- tape$gradient(cdf, X_tensor)

hist(X, freq = FALSE, breaks = 200)
lines(density(X))
lines(X, as.numeric(grads), type = 'p')
