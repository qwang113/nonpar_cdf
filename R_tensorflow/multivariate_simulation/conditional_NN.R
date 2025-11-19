rm(list = ls())
library(keras)
library(tensorflow)
library(ggplot2)
library(mvtnorm) 
use_condaenv("tf_gpu")
# Load necessary library
library(MASS)  # for mvrnorm()

# Set random seed for reproducibility
set.seed(42)

# mean_vector <- c(0,0)
# correlation <- 0.5
# cov_mat <- matrix(c(1,correlation, correlation,1), ncol = 2)
# samples <- rmvnorm(10000, mean = mean_vector, sigma = cov_mat)

n <- 1000

mean1 <- c(5, 5)
cov1 <- matrix(c(1, -0.7*1, -0.7*1, 1), 2, 2)

mean2 <- c(2, 2)
cov2 <- matrix(c(1, 0.5, 0.5, 1), 2, 2)

weights <- c(0.5, 0.5)

samples <- matrix(NA, nrow = n, ncol = 2)

for (i in 1:n) {
  component <- sample(1:2, size = 1, prob = weights)
  if (component == 1) {
    samples[i, ] <- rmvnorm(1, mean1, cov1)
  } else {
    samples[i, ] <- rmvnorm(1, mean2, cov2)
  }
}


x_input <- samples %>% tf$convert_to_tensor( dtype = tf$float32)

F1 <- keras_model_sequential() %>%
  layer_dense(units = 100, activation = "tanh", input_shape = c(1), kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 100, activation = "tanh", kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 1  , activation = "sigmoid", kernel_constraint = constraint_nonneg())
F2 <- keras_model_sequential() %>%
  layer_dense(units = 100, activation = "tanh", input_shape = c(1), kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 100, activation = "tanh", kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 1  , activation = "sigmoid", kernel_constraint = constraint_nonneg())



set_weights(F1, lapply(get_weights(F1), abs))
set_weights(F2, lapply(get_weights(F2), abs))

rho_raw <- tf$Variable(initial_value = 0.0, dtype = tf$float32, trainable = TRUE)

custom_loss <- function(x_input) {
  x1_tensor <- tf$convert_to_tensor(x_input[, 1, drop = FALSE], dtype = tf$float32)
  x2_tensor <- tf$convert_to_tensor(x_input[, 2, drop = FALSE], dtype = tf$float32)
  
  with(tf$GradientTape(persistent = TRUE) %as% tape, {
    
    tape$watch(x1_tensor)
    tape$watch(x2_tensor)
    
    cdf1 <- F1(x1_tensor)
    cdf2 <- F2(x2_tensor)
    # This is an approximation to probit function (inverse standard normal CDF) in TF, it works well
    z1 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf1 - 1.0)
    z2 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf2 - 1.0)
    
    # Compute the correlation as covariance divided by the product of standard deviations
    curr_rho <- tf$math$tanh(rho_raw)
    lJ1 <- log(tape$gradient(z1, x1_tensor))
    lJ2 <- log(tape$gradient(z2, x2_tensor))
    lpdfz <- -tf$math$log(2 * pi) - 0.5 * tf$math$log(1 - curr_rho^2) - 0.5 / (1 - curr_rho^2) * (z1^2 - 2 * curr_rho * z1 * z2 + z2^2)
  })
  loss <- -lpdfz - lJ1 - lJ2
  return(tf$reduce_sum(loss))  
}

# cor(as.numeric(z1), as.numeric(z2))
# custom_loss(x_input)

optimizer <- optimizer_adam(lr = 0.1)
epochs <- 1000

loss_history <- numeric(epochs)
rho_vec <- numeric(epochs)

for (epoch in 1:epochs) {
  with(tf$GradientTape(persistent = TRUE) %as% tape, {
    loss_value <- custom_loss(x_input)
  })
  
  trainable_vars <- c(F1$trainable_variables, F2$trainable_variables, list(rho_raw))
  
  grads <- tape$gradient(loss_value, trainable_vars)
  
  optimizer$apply_gradients(purrr::transpose(list(grads, trainable_vars)))
  loss_history[epoch] <- as.numeric(loss_value)
  curr_rho <- tf$math$tanh(rho_raw)
  rho_vec[epoch] <- as.numeric(curr_rho)
  
  if (epoch %% 100 == 0) {
    x1_tensor <- tf$convert_to_tensor(x_input[, 1, drop = FALSE], dtype = tf$float32)
    x2_tensor <- tf$convert_to_tensor(x_input[, 2, drop = FALSE], dtype = tf$float32)
    cdf1 <- F1(x1_tensor)
    cdf2 <- F2(x2_tensor)
      # This is an approximation to probit function (inverse standard normal CDF) in TF, it works well
    z1 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf1 - 1.0)
    z2 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf2 - 1.0)
    plot(as.numeric(z1),as.numeric(z2))
    cat(sprintf("Epoch %d: loss = %.5f, curr_rho = %.5f \n", epoch, loss_history[epoch],curr_rho ))
  }
}  
plot(rho_vec)

coords <- as.matrix(expand.grid(seq(from = 0, to = 20, by = 0.1),(seq(from = 0, to = 20, by = 0.1))))

x1_tensor <- tf$convert_to_tensor(as.numeric(coords[,1]), dtype = tf$float32)
x2_tensor <- tf$convert_to_tensor(as.numeric(coords[,2]), dtype = tf$float32)
n_samples <- as.integer(nrow(coords))
x1_tensor <- tf$reshape(x1_tensor, shape = c(n_samples, 1L))
x2_tensor <- tf$reshape(x2_tensor, shape = c(n_samples, 1L))

with(tf$GradientTape(persistent = TRUE) %as% tape, {
  
  tape$watch(x1_tensor)
  tape$watch(x2_tensor)
  
  cdf1 <- F1(x1_tensor)
  cdf2 <- F2(x2_tensor)
  
  # This is an approximation to probit function (inverse standard normal CDF) in TF, it works well
  z1 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf1 - 1.0)
  z2 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf2 - 1.0)
  
})
J1 <- tape$gradient(z1, x1_tensor)
J2 <- tape$gradient(z2, x2_tensor)

ppred <- dmvnorm(cbind(as.numeric(z1),as.numeric(z2)), mean = rep(0,2), sigma = matrix(c(1,as.numeric(curr_rho),as.numeric(curr_rho),1), ncol = 2))*as.numeric(J1)*as.numeric(J2)


ptrue <- weights[1]*dmvnorm( coords, mean = mean1, sigma = cov1) + weights[2]*dmvnorm( coords, mean = mean2, sigma = cov2)

data <- data.frame(longitude = coords[,1], latitude = coords[,2], response1 = ppred, response2 = ptrue)

p1 <- ggplot(data, aes(x = longitude, y = latitude, fill = response1)) +
  geom_raster() +
  scale_fill_gradientn(colors = terrain.colors(10)) +
  labs(title = "Spatial Data Raster", x = "Longitude", y = "Latitude", fill = "Response") +
  theme_minimal()

p1.1 <- ggplot() +
  geom_point(aes(x = as.numeric(x_input[,1]), y = as.numeric(x_input[,2]) )) +
  xlim(0, 20) +  
  ylim(0, 20)

cowplot::plot_grid(p1,p1.1)

p2 <- ggplot(data, aes(x = longitude, y = latitude, fill = response2)) +
  geom_raster() +
  scale_fill_gradientn(colors = terrain.colors(10)) +
  labs(title = "Spatial Data Raster", x = "Longitude", y = "Latitude", fill = "Response") +
  theme_minimal()
cowplot::plot_grid(p1,p2)


