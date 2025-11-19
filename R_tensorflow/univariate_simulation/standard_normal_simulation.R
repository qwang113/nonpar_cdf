rm(list = ls())
library(keras)
library(tensorflow)
library(ggplot2)
use_condaenv("tf_gpu")

x_input <- matrix(rnorm(10000), ncol = 1) %>% tf$convert_to_tensor( dtype = tf$float32)

non_par_NN <- keras_model_sequential() %>%
  layer_dense(units = 100, activation = "sigmoid", input_shape = c(1), constraint_nonneg()) %>%
  layer_dense(units = 100, activation = "sigmoid", constraint_nonneg()) %>%
  layer_dense(units = 1  , activation = "sigmoid", constraint_nonneg())
set_weights(non_par_NN, lapply(get_weights(non_par_NN), abs))

custom_loss <- function(x_input) {
  with(tf$GradientTape() %as% tape, {
    tape$watch(x_input)  # Watch input for differentiation
    y_out <- non_par_NN(x_input, training = TRUE)  # Forward pass
  })
  # Compute dy/dx
  dy_dx <- log(tape$gradient(y_out, x_input))
  
  # Define loss as negative gradient
  loss_value <- -tf$reduce_mean(dy_dx)  # Minimize negative gradient → Increase dy/dx
  
  return(loss_value)
}


train_step <- function(x_input) {
  with(tf$GradientTape() %as% tape, {
    loss_value <- custom_loss(x_input)
  })
  
  # Compute gradients
  gradients <- tape$gradient(loss_value, non_par_NN$trainable_variables)
  
  # Apply gradients to optimize model
  optimizer$apply_gradients(purrr::transpose(list(gradients, non_par_NN$trainable_variables)))
  
  return(loss_value)
}

# Define optimizer
optimizer <- optimizer_adam()



epochs <- 5000

# Initialize vector to store loss values
loss_history <- numeric(epochs)

# Open a new plotting window
plot(1, type = "n", xlim = c(1, epochs), ylim = c(0, 1),  # Adjust ylim based on expected loss range
     xlab = "Epoch", ylab = "Loss", main = "Training Loss Traceplot")

# Training loop with live updating plot
for (epoch in 1:epochs) {
  loss_value <- train_step(x_input)  # Perform training step
  loss_history[epoch] <- as.numeric(loss_value)  # Store loss
  
  # Update plot every 100 epochs
  if (epoch %% 100 == 0) {
    plot(1:epoch, loss_history[1:epoch], type = "l", col = "blue",
         xlim = c(1, epochs), ylim = range(loss_history, na.rm = TRUE),  # Adjust Y-axis dynamically
         xlab = "Epoch", ylab = "Loss", main = "Training Loss Traceplot")
    
    # Find indices for every 100 epochs up to the current epoch
    annotation_epochs <- seq(100, epoch, by = 100)
    
    # Plot points and add text labels for all 100-epoch intervals
    points(annotation_epochs, loss_history[annotation_epochs], col = "red", pch = 16)  # Mark points
    text(annotation_epochs, loss_history[annotation_epochs], 
         labels = round(loss_history[annotation_epochs], 4), 
         pos = 3, col = "red", cex = 0.8)  # Display loss values
    
    cat("Epoch:", epoch, " Loss:", loss_history[epoch], "\n")  # Print progress
  }
}

x_pred <- seq(from = -3, to = 3, by = 0.1)
y_pred <- non_par_NN %>% predict(x_pred)
pnorms <- pnorm(x_pred)

plot_df <- data.frame(
  x = x_pred,  # Convert matrix to vector for ggplot
  y_pred = y_pred,  # NN predictions
  pnorms = pnorms  # Normal density function
)

# Plot using ggplot2
ggplot(plot_df, aes(x = x)) +
  geom_line(aes(y = y_pred, color = "NN Prediction"), size = 1) +  # NN predictions in red
  geom_line(aes(y = pnorms, color = "Normal Density"), size = 1) +  # Normal density in blue
  scale_color_manual(values = c("NN Prediction" = "red", "Normal Density" = "blue")) +
  labs(title = "Neural Network Predictions vs. Normal Density",
       x = "x", y = "Value", color = "Legend") +
  theme_minimal()

