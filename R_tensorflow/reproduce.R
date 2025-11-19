rm(list = ls())
library(keras)
library(tensorflow)
library(ggplot2)
use_condaenv("tf_gpu")
# Sampling from a Gaussian mixture model 
set.seed(123)  # For reproducibility

# Define mixture model parameters
n_samples <- 10000
weights <- c(0.25, 0.5, 0.25)  # Mixture weights
means <- c(-2, 0, 2)  # Means of the three components
sds <- c(0.5, 0.1, 0.5)  # Standard deviations
# Sample component indices based on weights
components <- sample(1:3, size = n_samples, replace = TRUE, prob = weights)

# Generate samples from the corresponding Gaussian distributions
x_input <- rnorm(n_samples, mean = means[components], sd = sds[components])
x_input <- matrix(x_input, ncol = 1) %>% tf$convert_to_tensor( dtype = tf$float32)


non_par_NN <- keras_model_sequential() %>%
  layer_dense(units = 100, activation = "sigmoid", input_shape = c(1), constraint_nonneg()) %>%
  layer_dense(units = 100, activation = "sigmoid", constraint_nonneg()) %>%
  layer_dense(units = 1  , activation = "sigmoid", constraint_nonneg())
set_weights(non_par_NN, lapply(get_weights(non_par_NN), abs))