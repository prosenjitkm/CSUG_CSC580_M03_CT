import logging
from pathlib import Path

try:
    import numpy as np
    import tensorflow as tf
    import matplotlib.pyplot as plt
except ImportError as error:
    raise SystemExit(
        "This program requires numpy, tensorflow, and matplotlib. "
        "Install them with: pip install numpy tensorflow matplotlib"
    ) from error


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
GENERATED_DIR = Path("generated")


def get_tensorflow_v1_api():
    """Return the TensorFlow 1.x graph APIs, even when running TensorFlow 2.x."""
    if hasattr(tf, "compat") and hasattr(tf.compat, "v1"):
        logger.info("Using TensorFlow 2.x compatibility mode for TensorFlow 1.x APIs.")
        tf.compat.v1.disable_eager_execution()
        return tf.compat.v1

    logger.info("Using native TensorFlow 1.x APIs.")
    return tf


def main():
    logger.info("Starting TensorFlow linear regression program.")
    GENERATED_DIR.mkdir(exist_ok=True)
    logger.info("Plot images will be saved in: %s", GENERATED_DIR.resolve())

    tf_v1 = get_tensorflow_v1_api()

    # Set fixed random seeds so the same random values are created each run.
    logger.info("Setting fixed random seeds for NumPy and TensorFlow.")
    np.random.seed(101)
    tf_v1.set_random_seed(101)

    # Generate the starting linear data. There are 50 points from 0 to 50.
    logger.info("Generating 50 linear x and y data points from 0 to 50.")
    x = np.linspace(0, 50, 50).astype(np.float32)
    y = np.linspace(0, 50, 50).astype(np.float32)

    # Add random noise so the data looks like real training data instead of
    # a perfect straight line.
    logger.info("Adding random noise to the x and y values.")
    x += np.random.uniform(-4, 4, 50)
    y += np.random.uniform(-4, 4, 50)
    x = x.astype(np.float32)
    y = y.astype(np.float32)

    n = len(x)
    logger.info("Prepared %d training examples.", n)

    # Step 1: Plot the training data.
    logger.info("Step 1: Plotting the original training data.")
    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, color="blue", label="Training Data")
    plt.xlabel("Input X")
    plt.ylabel("Output Y")
    plt.title("Training Data")
    plt.legend()
    plt.grid(True)
    training_plot_path = GENERATED_DIR / "training_data.png"
    plt.savefig(training_plot_path, dpi=300, bbox_inches="tight")
    logger.info("Saved training data plot to %s.", training_plot_path)
    plt.show()

    # Step 2: Create placeholders for training examples.
    logger.info("Step 2: Creating TensorFlow placeholders for X and Y.")
    X = tf_v1.placeholder(tf.float32, name="X")
    Y = tf_v1.placeholder(tf.float32, name="Y")

    # Step 3: Declare trainable TensorFlow variables for weight and bias. These
    # values are updated by gradient descent during training.
    logger.info("Step 3: Creating trainable weight and bias variables.")
    W = tf.Variable(np.random.randn(), dtype=tf.float32, name="weight")
    b = tf.Variable(np.random.randn(), dtype=tf.float32, name="bias")

    # Step 4: Define hyperparameters.
    logger.info("Step 4: Setting model hyperparameters.")
    learning_rate = 0.01
    training_epochs = 1000
    logger.info("Learning rate: %.4f; training epochs: %d.", learning_rate, training_epochs)

    # Step 5: Define the hypothesis, cost function, and optimizer.
    # Hypothesis: predicted y value from the linear equation y = W*x + b.
    # Cost: mean squared error scaled by 1 / (2*n).
    # Optimizer: gradient descent, which updates W and b to reduce cost.
    logger.info("Step 5: Building hypothesis, cost function, and optimizer.")
    hypothesis = W * X + b
    cost = tf.reduce_sum(tf.pow(hypothesis - Y, 2)) / (2 * n)
    optimizer = tf_v1.train.GradientDescentOptimizer(learning_rate).minimize(cost)

    init = tf_v1.global_variables_initializer()

    # Step 6: Implement the training process inside a TensorFlow session.
    logger.info("Step 6: Opening TensorFlow session and starting training.")
    with tf_v1.Session() as sess:
        logger.info("Initializing TensorFlow variables.")
        sess.run(init)

        for epoch in range(training_epochs):
            # Feed one training example at a time into the optimizer.
            for x_value, y_value in zip(x, y):
                sess.run(optimizer, feed_dict={X: x_value, Y: y_value})

            # Log and print progress every 100 epochs so the training trend is visible.
            if (epoch + 1) % 100 == 0:
                current_cost = sess.run(cost, feed_dict={X: x, Y: y})
                current_weight = sess.run(W)
                current_bias = sess.run(b)
                progress_message = (
                    f"Epoch {epoch + 1:4d}: "
                    f"cost={current_cost:.4f}, "
                    f"W={current_weight:.4f}, "
                    f"b={current_bias:.4f}"
                )
                logger.info(progress_message)
                print(progress_message)

        training_cost = sess.run(cost, feed_dict={X: x, Y: y})
        weight = sess.run(W)
        bias = sess.run(b)

        # Step 7: Print final results.
        logger.info("Step 7: Training complete. Printing final model results.")
        print("\nTraining complete")
        print(f"Training cost: {training_cost:.4f}")
        print(f"Weight: {weight:.4f}")
        print(f"Bias: {bias:.4f}")

        # Use the learned weight and bias to predict the next output value.
        next_input = np.float32(51.0)
        predicted_output = weight * next_input + bias
        logger.info(
            "Predicted output for next input %.1f is %.4f.",
            next_input,
            predicted_output,
        )
        print(f"Predicted output for x={next_input:.1f}: {predicted_output:.4f}")

        # Step 8: Plot the fitted line on top of the original data.
        logger.info("Step 8: Plotting the fitted regression line over the data.")
        plt.figure(figsize=(10, 6))
        plt.scatter(x, y, color="blue", label="Training Data")
        plt.plot(x, weight * x + bias, color="red", label="Fitted Line")
        plt.xlabel("Input X")
        plt.ylabel("Output Y")
        plt.title("Linear Regression Fit Using TensorFlow")
        plt.legend()
        plt.grid(True)
        fitted_line_plot_path = GENERATED_DIR / "fitted_line.png"
        plt.savefig(fitted_line_plot_path, dpi=300, bbox_inches="tight")
        logger.info("Saved fitted line plot to %s.", fitted_line_plot_path)
        plt.show()

    logger.info("Program finished successfully.")


if __name__ == "__main__":
    main()
