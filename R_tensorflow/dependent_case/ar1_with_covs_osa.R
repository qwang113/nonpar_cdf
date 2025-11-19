rm(list = ls())
library(keras)
library(tensorflow)
library(ggplot2)
library(mvtnorm) 
use_condaenv("tf_gpu")

library(keras)
set.seed(77)
ConstraintInput1Nonneg <- R6::R6Class("ConstraintInput1Nonneg",
                                      inherit = KerasConstraint,
                                      public = list(
                                        call = function(w) {
                                          input_dim <- k_int_shape(w)[[1]]
                                          output_dim <- k_int_shape(w)[[2]]
                                          first_row <- w[1, , drop = FALSE]  # shape [1, output_dim]
                                          rest_rows <- w[2:input_dim, , drop = FALSE]  # shape [input_dim-1, output_dim]
                                          constrained_first_row <- k_relu(first_row)
                                          k_concatenate(list(constrained_first_row, rest_rows), axis = 1)
                                        }
                                      )
)
partial_nonneg_constraint <- ConstraintInput1Nonneg$new()




# Simulation Study
covariates1 <- rnorm(1000, pi/2,1)
covariates2 <- rnorm(1000,0,1)
covariates3 <- rnorm(1000,1,1)

covariates <- cbind(covariates1,covariates2,covariates3)
rho <- 0.8
sim_dat <- cbind(matrix(5*arima.sim(n = 1000, list(ar = c(rho))), ncol = 1) + 2*sin(covariates[,1]) +
                   3*cos(covariates[,2]) + covariates[,3]^3, covariates)

train_idx <- 1:900
test_idx <- (1:nrow(sim_dat))[-train_idx]
train_dat <- sim_dat[train_idx,]
test_dat <- sim_dat[-train_idx,]

Fx <- keras_model_sequential() %>%
  layer_dense(units = 100, activation = "tanh", input_shape = c(ncol(sim_dat)), kernel_constraint = partial_nonneg_constraint ) %>%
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
  train_tensor <- tf$convert_to_tensor(X, dtype = tf$float32)
  # X_tensor <- tf$reshape(tf$convert_to_tensor(X[,1, drop = FALSE], dtype = tf$float32), shape = c(as.integer(length(X)), 1L))
  with(tf$GradientTape(persistent = TRUE) %as% tape, {
    tape$watch(train_tensor)
    cdf <- Fx(train_tensor, training = TRUE)
    z <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf - 1.0)
  })
  
  full_tensor <- tf$convert_to_tensor(sim_dat, dtype = tf$float32)
  
  grads <- tape$gradient(z, train_tensor)[,1]
  rho <- tf$tanh(rho_unconstrained)
  cov_mat <- create_ar1_cov(as.numeric(full_tensor$shape[1]), rho = rho)
  py_train_idx <- as.integer(train_idx-1)
  sub_rows <- tf$gather(cov_mat, py_train_idx, axis = 0L)  # shape: [length(idx), n]
  cov_train <- tf$gather(sub_rows, py_train_idx, axis = 1L) # shape: [length(idx), length(idx)]
  
  L <- tf$linalg$cholesky(cov_train)
  sol <- tf$linalg$triangular_solve(L, z)
  quad_term <- tf$reduce_sum(tf$square(sol))
  logdet <- 2 * tf$reduce_sum(tf$math$log(tf$linalg$diag_part(L)))
  llh <- -0.5 * (quad_term + logdet + as.numeric(tf$shape(train_tensor)[1]) * tf$math$log(2 * pi))
  loss <- -llh - tf$reduce_sum(log(grads))
  return(loss)  
}

optimizer <- optimizer_adam(lr = 0.1)
epochs <- 1000

loss_history <- numeric(epochs)
rho_vec <- numeric(epochs)


for (epoch in 1:epochs) {
  with(tf$GradientTape() %as% tape, {
    loss_value <- custom_loss(train_dat)
  })
  trainable_vars <- c(Fx$trainable_variables, rho_unconstrained)
  grads <- tape$gradient(loss_value, trainable_vars)
  
  optimizer$apply_gradients(purrr::transpose(list(grads, trainable_vars)))
  loss_history[epoch] <- as.numeric(loss_value)
  rho_vec[epoch] <- curr_rho <- as.numeric( tf$tanh(rho_unconstrained))
  
  if (epoch %% 100 == 0) {
    cat(sprintf("Epoch %d: loss = %.5f, curr_rho = %.5f \n", epoch, loss_history[epoch], as.numeric( tf$tanh(rho_unconstrained)) ))
  }
}  

# Prediction
full_tensor <- tf$convert_to_tensor(sim_dat, dtype = tf$float32)
with(tf$GradientTape(persistent = TRUE) %as% tape, {
  tape$watch(full_tensor)
  cdf <- Fx(full_tensor, training = TRUE)
  full_z <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf - 1.0)
})
full_cov <- as.matrix(create_ar1_cov(as.numeric(full_tensor$shape[1]), rho = curr_rho))

# Make one step ahead prediction

Fx_inverse_batch <- function(Fx, p_vec, cov_mat, lower = -200, upper = 200) {
  n <- length(p_vec)
  stopifnot(nrow(cov_mat) == n)
  
  x1_vec <- sapply(1:n, function(i) {
    p <- p_vec[i]
    x_fixed <- cov_mat[i, ]
    
    f_target <- function(x1_val) {
      x_input <- matrix(c(x1_val, x_fixed), nrow = 1)
      y_pred <- Fx(tf$constant(x_input))
      as.numeric(y_pred) - p
    }
    
    uniroot(f_target, lower = lower, upper = upper)$root
  })
  
  return(x1_vec)
}

pred_size <- 100
osa_pred_y <- matrix(NA, nrow = length(test_idx), ncol = pred_size)

for (pred_idx in (nrow(train_dat)+1):nrow(sim_dat)) {
  print(pred_idx)
  obs_idx <- 1:(pred_idx-1)
  obs_z <- as.matrix(full_z)[1:(pred_idx-1)]
  sig11 <- full_cov[obs_idx, obs_idx]
  sig22 <- full_cov[pred_idx, pred_idx]
  sig12 <- full_cov[obs_idx, pred_idx]
  sig21 <- full_cov[pred_idx, obs_idx]
  pred_z_mu <- sig21%*%solve(sig11)%*%as.matrix(obs_z)
  pred_z_sig <- sig22 - sig21%*%solve(sig11)%*%sig12

  pred_z <- rmvnorm(pred_size, mean = pred_z_mu, sigma = pred_z_sig)
  pred_q <- pnorm(pred_z)
  for (i in 1:pred_size) {
    osa_pred_y[pred_idx-nrow(train_dat) ,i] <- Fx_inverse_batch(Fx, p_vec = pred_q[i,], cov_mat = matrix(test_dat[pred_idx-nrow(train_dat),-1], nrow = 1))
  }
  
}

library(ggplot2)

plot_df <- data.frame(
  idx = 1:100,
  truth = sim_dat[901:1000, 1],
  pred_mean = apply(osa_pred_y, 1, mean),
  pred_lower = apply(osa_pred_y, 1, quantile, probs = 0.025),
  pred_upper = apply(osa_pred_y, 1, quantile, probs = 0.975)
)

ggplot(plot_df, aes(x = idx)) +
  geom_ribbon(aes(ymin = pred_lower, ymax = pred_upper), fill = "blue", alpha = 0.2) +
  geom_line(aes(y = pred_mean), color = "red", linewidth = 1) +
  geom_point(aes(y = truth), color = "black", size = 1.5) +
  labs(
    title = "Prediction vs Ground Truth (with 95% CI)",
    x = "Index",
    y = "Value"
  ) +
  theme_minimal()

