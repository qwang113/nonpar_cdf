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
n <- 10000

mean1 <- c(2, 7)
cov1 <- matrix(c(1, 0.7*1, 0.7*1, 1), 2, 2)

mean2 <- c(7, 2)
cov2 <- matrix(c(1, -0.7, -0.7, 1), 2, 2)

mean3 <- c(4,4)
cov3 <- matrix(c(1, 0.5,0.5,1),2,2)

weights <- c(0.3, 0.3, 0.4)

samples <- matrix(NA, nrow = n, ncol = 2)
component <- sample(1:3, size = n, prob = weights, replace = TRUE)
for (i in 1:n) {
  if (component[i] == 1) {
    samples[i, ] <- rmvnorm(1, mean1, cov1)
  } else if(component[i] == 2) {
    samples[i, ] <- rmvnorm(1, mean2, cov2)
  } else {
    samples[i, ] <- rmvnorm(1, mean3, cov3)
  }
}

x_input <- samples %>% tf$convert_to_tensor( dtype = tf$float32)

F1 <- keras_model_sequential() %>%
  layer_dense(units = 100, activation = "tanh", input_shape = c(1), kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 100, activation = "tanh", kernel_constraint = constraint_nonneg()) %>%
  layer_dense(units = 1  , activation = "sigmoid", kernel_constraint = constraint_nonneg())

F2_1 <- keras_model_sequential() %>%
  layer_dense(units = 200, activation = "tanh", input_shape = c(2)) %>%
  layer_dense(units = 1  , activation = "sigmoid", kernel_constraint = constraint_nonneg())



set_weights(F1, lapply(get_weights(F1), abs))
set_weights(F2_1, lapply(get_weights(F2_1), abs))


custom_loss <- function(x_input) {
  x1_tensor <- tf$Variable(x_input[, 1, drop = FALSE], dtype = tf$float32)
  x2_tensor <- tf$Variable(x_input[, 2, drop = FALSE], dtype = tf$float32)
  
  # Calculate marginal cdf for variable 1
  with(tf$GradientTape(persistent = TRUE) %as% tape1, {
    tape1$watch(x1_tensor)
    cdf1 <- F1(x1_tensor, training = TRUE)
  })
  # Calculate conditional cdf for variable 2 given variable 1
  with(tf$GradientTape(persistent = TRUE) %as% tape2, {
    tape2$watch(x_input)
    cdf2_1 <- F2_1(x_input, training = TRUE)
  })
  
  f1 <- tape1$gradient(cdf1, x1_tensor)
  f2_1 <- tape2$gradient(cdf2_1, x_input)[,2, drop = FALSE]

  
  loss <- -log(f1)-log(f2_1)
  return(tf$reduce_mean(loss))  
}

# cor(as.numeric(z1), as.numeric(z2))
# custom_loss(x_input)

optimizer <- optimizer_adam(lr = 0.01)
epochs <- 2000

loss_history <- numeric(epochs)
rho_vec <- numeric(epochs)

for (epoch in 1:epochs) {
  with(tf$GradientTape() %as% tape, {
    loss_value <- custom_loss(x_input)
  })
  
  trainable_vars <- c(F1$trainable_variables, F2_1$trainable_variables)
  grads <- tape$gradient(loss_value, trainable_vars)
  optimizer$apply_gradients(purrr::transpose(list(grads, trainable_vars)))
  
  weights2 <- get_weights(F2_1)
  weights2[[1]][2,] <- pmax(weights2[[1]][2,], 0) 
  set_weights(F2_1, weights2)
  loss_history[epoch] <- as.numeric(loss_value)
  if (epoch %% 100 == 0) {
  cat(sprintf("Epoch %d: loss = %.5f\n", epoch, loss_history[epoch]))
  }
}  
# Make some predictions

coords <- as.matrix(expand.grid(seq(from = 0, to = 10, by = 0.1),(seq(from = 0, to = 10, by = 0.1))))

x1_tensor_pred <- tf$convert_to_tensor(as.numeric(coords[,1]), dtype = tf$float32)
x2_tensor_pred <- tf$convert_to_tensor(as.numeric(coords[,2]), dtype = tf$float32)
n_samples <- as.integer(nrow(coords))
x1_tensor_pred <- tf$reshape(x1_tensor_pred, shape = c(n_samples, 1L))
x2_tensor_pred <- tf$reshape(x2_tensor_pred, shape = c(n_samples, 1L))
x_input_pred <-  tf$convert_to_tensor(as.matrix(coords), dtype = tf$float32)

# Calculate marginal cdf for variable 1
with(tf$GradientTape(persistent = TRUE) %as% tape1_pred, {
  tape1_pred$watch(x1_tensor_pred)
  cdf1_pred <- F1(x1_tensor_pred, training = TRUE)
})
# Calculate conditional cdf for variable 2 given variable 1
with(tf$GradientTape(persistent = TRUE) %as% tape2_pred, {
  tape2_pred$watch(x_input_pred)
  cdf2_1_pred <- F2_1(x_input_pred, training = TRUE)
})

f1_pred <- tape1_pred$gradient(cdf1_pred, x1_tensor_pred)
f2_1_pred <- tape2_pred$gradient(cdf2_1_pred, x_input_pred)[,2, drop = FALSE]


ppred <- as.numeric(f1_pred*f2_1_pred)

ptrue <- weights[1]*dmvnorm( coords, mean = mean1, sigma = cov1) + weights[2]*dmvnorm( coords, mean = mean2, sigma = cov2) + weights[3]*dmvnorm( coords, mean = mean3, sigma = cov3)
# ptrue <- dmvnorm( coords, mean = mean1, sigma = cov1)

data <- data.frame(longitude = coords[,1], latitude = coords[,2], response1 = ppred, response2 = ptrue)

p1 <- ggplot(data, aes(x = longitude, y = latitude, fill = response1)) +
  geom_raster() +
  scale_fill_gradientn(colors = terrain.colors(10),limits = c(0, 0.1)) +
  labs(title = "Estimated PDF", x = "Longitude", y = "Latitude", fill = "Response") +
  theme_minimal()+
  theme(legend.position = "bottom")


p2 <- ggplot(data, aes(x = longitude, y = latitude, fill = response2)) +
  geom_raster() +
  scale_fill_gradientn(colors = terrain.colors(10),limits = c(0, 0.1)) +
  labs(title = "True PDF", x = "Longitude", y = "Latitude", fill = "Probability") +
  theme_minimal()+
  theme(legend.position = "bottom")
print(cowplot::plot_grid(p1,p2))

