rm(list = ls())
library(keras)
library(tensorflow)
library(ggplot2)
library(mvtnorm) 
use_condaenv("tf_gpu")
library(MASS) 


set.seed(42)
n <- 10000


shape1_a <- 2
shape1_b <- 5
shape2_a <- 3
shape2_b <- 4

cov_matrix <- matrix(c(1, 0.5, 0.5, 1), 2, 2)
norm_samples <- mvrnorm(n, mu = c(0, 0), Sigma = cov_matrix)


x1 <- qbeta(pnorm(norm_samples[,1]), shape1_a, shape1_b)
x2 <- qbeta(pnorm(norm_samples[,2]), shape2_a, shape2_b)

x_input <- cbind(x1,x2) %>% tf$convert_to_tensor( dtype = tf$float32)

F1 <- keras_model_sequential() %>%
  layer_dense(units = 10, activation = "tanh", input_shape = c(1), kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 10, activation = "tanh", kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 1  , activation = "sigmoid", kernel_constraint = constraint_nonneg())

F2 <- keras_model_sequential() %>%
  layer_dense(units = 10, activation = "tanh", input_shape = c(1), kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 10, activation = "tanh", kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 1  , activation = "sigmoid", kernel_constraint = constraint_nonneg())



set_weights(F1, lapply(get_weights(F1), abs))
set_weights(F2, lapply(get_weights(F2), abs))


custom_loss <- function(x_input) {
  x1_tensor <- tf$convert_to_tensor(x_input[, 1, drop = FALSE], dtype = tf$float32)
  x2_tensor <- tf$convert_to_tensor(x_input[, 2, drop = FALSE], dtype = tf$float32)
  
  with(tf$GradientTape() %as% tape1, {
    tape1$watch(x1_tensor)
    cdf1 <- F1(x1_tensor, training = TRUE)
    z1 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf1 - 1.0)
  })
  
  with(tf$GradientTape() %as% tape2, {
    tape2$watch(x2_tensor)
    cdf2 <- F2(x2_tensor, training = TRUE)
    z2 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf2 - 1.0)
  })
  
  # Compute the correlation as covariance divided by the product of standard deviations
  curr_rho <- tf$convert_to_tensor(cor(as.numeric(z1),as.numeric(z2)), dtype = tf$float32)
  lJ1 <- log(tape1$gradient(z1, x1_tensor))
  lJ2 <- log(tape2$gradient(z2, x2_tensor))
  lpdfz <- -tf$math$log(2 * pi) - 0.5 * tf$math$log(1 - curr_rho^2) - 0.5 / (1 - curr_rho^2) * (z1^2 - 2 * curr_rho * z1 * z2 + z2^2)
  
  loss <- -lpdfz - lJ1 - lJ2
  return(tf$reduce_sum(loss))  
}

# cor(as.numeric(z1), as.numeric(z2))
# custom_loss(x_input)

optimizer <- optimizer_adam(lr = 0.01)
epochs <- 1000

loss_history <- numeric(epochs)
rho_vec <- numeric(epochs)

for (epoch in 1:epochs) {
  with(tf$GradientTape() %as% tape, {
    loss_value <- custom_loss(x_input)
  })
  
  trainable_vars <- c(F1$trainable_variables, F2$trainable_variables)
  
  grads <- tape$gradient(loss_value, trainable_vars)
  
  optimizer$apply_gradients(purrr::transpose(list(grads, trainable_vars)))
  loss_history[epoch] <- as.numeric(loss_value)
  
  x1_tensor <- tf$convert_to_tensor(x_input[, 1, drop = FALSE], dtype = tf$float32)
  x2_tensor <- tf$convert_to_tensor(x_input[, 2, drop = FALSE], dtype = tf$float32)
  cdf1 <- F1(x1_tensor, training = TRUE)
  cdf2 <- F2(x2_tensor, training = TRUE)
  # This is an approximation to probit function (inverse standard normal CDF) in TF, it works well
  z1 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf1 - 1.0)
  z2 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf2 - 1.0)
  curr_rho <- tf$convert_to_tensor(cor(as.numeric(z1),as.numeric(z2)), dtype = tf$float32)
  
  rho_vec[epoch] <- as.numeric(curr_rho)
  
  if (epoch %% 100 == 0) {
    plot(as.numeric(z1),as.numeric(z2), xlim = c(-5,5), ylim = c(-5,5))
    cat(sprintf("Epoch %d: loss = %.5f, curr_rho = %.5f \n", epoch, loss_history[epoch],curr_rho ))
  }
}  
plot(rho_vec)

coords <- as.matrix(expand.grid(seq(from = 0, to = 1, by = 0.01),(seq(from = 0, to = 1, by = 0.01))))

x1_tensor <- tf$convert_to_tensor(as.numeric(coords[,1]), dtype = tf$float32)
x2_tensor <- tf$convert_to_tensor(as.numeric(coords[,2]), dtype = tf$float32)
n_samples <- as.integer(nrow(coords))
x1_tensor <- tf$reshape(x1_tensor, shape = c(n_samples, 1L))
x2_tensor <- tf$reshape(x2_tensor, shape = c(n_samples, 1L))

with(tf$GradientTape() %as% tape1, {
  tape1$watch(x1_tensor)
  cdf1 <- F1(x1_tensor, training = TRUE)
  z1 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf1 - 1.0)
})

with(tf$GradientTape() %as% tape2, {
  tape2$watch(x2_tensor)
  cdf2 <- F2(x2_tensor, training = TRUE)
  z2 <- sqrt(2.0) * tf$math$erfinv(2.0 * cdf2 - 1.0)
})

J1 <- tape1$gradient(z1, x1_tensor)
J2 <- tape2$gradient(z2, x2_tensor)


ppred <- dmvnorm(cbind(as.numeric(z1),as.numeric(z2)), mean = rep(0,2), sigma = matrix(c(1,as.numeric(curr_rho),as.numeric(curr_rho),1), ncol = 2))*as.numeric(J1)*as.numeric(J2)

data <- data.frame(longitude = coords[,1], latitude = coords[,2], response1 = ppred)

p1 <- ggplot(data, aes(x = longitude, y = latitude, fill = response1)) +
  geom_raster() +
  scale_fill_gradientn(colors = terrain.colors(10)) +
  labs(title = "Spatial Data Raster", x = "Longitude", y = "Latitude", fill = "Response") +
  theme_minimal()

p1.1 <- ggplot() +
  geom_point(aes(x = as.numeric(x_input[,1]), y = as.numeric(x_input[,2]) )) +
  xlim(0, 1) +  
  ylim(0, 1)

cowplot::plot_grid(p1,p1.1)

n <- 10000


shape1_a <- 2
shape1_b <- 5
shape2_a <- 3
shape2_b <- 4

cov_matrix <- matrix(c(1, 0.5, 0.5, 1), 2, 2)
norm_samples <- mvrnorm(n, mu = c(0, 0), Sigma = cov_matrix)


x1 <- qbeta(pnorm(norm_samples[,1]), shape1_a, shape1_b)
x2 <- qbeta(pnorm(norm_samples[,2]), shape2_a, shape2_b)



density_estimate <- kde2d(x1, x2, n = 100, lims = c(0, 1, 0, 1))

# Convert to data frame for ggplot2
density_data <- data.frame(expand.grid(longitude = density_estimate$x, latitude = density_estimate$y),
                           response1 = as.vector(density_estimate$z))

# Plot density using contour/heatmap
p2 <- ggplot(density_data, aes(x = longitude, y = latitude, fill = response1)) +
  geom_raster() +
  scale_fill_gradientn(colors = terrain.colors(10)) +
  labs(title = "Bivariate Beta Density Raster", x = "x1", y = "x2", fill = "Density") +
  theme_minimal()


cowplot::plot_grid(p1,p2)

