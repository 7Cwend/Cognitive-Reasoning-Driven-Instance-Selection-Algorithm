import numpy as np
from pyspark import SparkConf
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from sklearn.neighbors import KNeighborsRegressor

class CRDISA:
    """
    CRDISA: A Distributed Instance Selection Algorithm Based on Cognitive Reasoning for Regression Tasks.
    
    Attributes:
        sc (SparkContext): The Spark context object.
        k_model (int): Number of neighbors for the internal inference engine (KNN).
        k_threshold (int): Number of neighbors for calculating soft boundaries.
        alpha (float): Sensitivity hyperparameter for soft boundaries.
    """

    def __init__(self, sc, k_model=9, k_threshold=9, alpha=2.5):
        self.sc = sc
        self.k_model = k_model
        self.k_threshold = k_threshold
        self.alpha = alpha

    def _calculate_soft_boundaries(self, val_rdd):
        """
        Phase 1: Calculates adaptive error boundaries (Theta) based on local variance.
        """
        # Collect validation data to driver for broadcasting
        val_list = np.array([v for _, v in val_rdd.sortByKey(ascending=True, numPartitions=1).collect()])
        
        # Broadcast variables to be used in workers
        bc_val = self.sc.broadcast((val_list, self.k_threshold, self.alpha))

        def _get_threshold_worker(partition):
            boundaries = []
            val_data_local = bc_val.value[0]
            X_val = val_data_local[:, :-1]
            Y_val = val_data_local[:, -1].flatten()
            k = bc_val.value[1]
            a = bc_val.value[2]

            for idx, row in partition:
                # Calculate Euclidean distance
                dists = np.sqrt(np.sum((X_val - row[:-1]) ** 2, axis=1))
                # Get indices of k-nearest neighbors (excluding self at index 0)
                neighbor_indices = np.argsort(dists)[1:k+1]
                # Formula: Theta = alpha * std_dev(neighbors)
                boundaries.append((idx, a * np.std(Y_val[neighbor_indices])))
            return boundaries

        threshold_rdd = val_rdd.mapPartitions(_get_threshold_worker)
        # print(f'Debug: Boundary Calculation Partition Count: {threshold_rdd.getNumPartitions()}')
        
        # Collect and broadcast thresholds as a dictionary
        threshold_dict = {k: v for k, v in threshold_rdd.sortByKey(ascending=True, numPartitions=1).collect()}
        return self.sc.broadcast(np.array(list(threshold_dict.values())))

    def _construct_expert_experts(self, train_rdd):
        """
        Phase 2: Constructs Instance Experts by building Difference Knowledge Bases.
        """
        # Broadcast raw training data (Optimization: O(N^2) -> O(N) network transmission)
        train_dict = {k: v for k, v in train_rdd.sortByKey(ascending=True, numPartitions=1).collect()}
        bc_train = self.sc.broadcast(train_dict)

        def _diff_worker(partition):
            knowledge_bases = []
            train_data_local = np.array(list(bc_train.value.values()))
            for idx, row in partition:
                # Calculate difference vectors: (x_i - x_j, y_i - y_j)
                diff_matrix = np.delete((row - train_data_local), idx, axis=0)
                knowledge_bases.append((idx, diff_matrix))
            return knowledge_bases

        diff_rdd = train_rdd.mapPartitions(_diff_worker)
        # print(f'Debug: Knowledge Base Partition Count: {diff_rdd.getNumPartitions()}')

        # Initialize Inference Engine (KNN) on difference space
        k = self.k_model # Local variable for closure
        def _init_model(data):
            return KNeighborsRegressor(n_neighbors=k).fit(data[:, :-1], data[:, -1].flatten())
        
        return diff_rdd.mapValues(_init_model), bc_train

    def _reasoning_and_evaluation(self, expert_rdd, val_rdd, bc_train, bc_thresholds):
        """
        Phase 3: Performs reasoning on validation data and generates the Cognitive Matrix.
        """
        # Collect validation data for broadcasting
        val_list = np.array([v for _, v in val_rdd.sortByKey(ascending=True, numPartitions=1).collect()])
        bc_val = self.sc.broadcast(val_list)

        def _reasoning_worker(partition):
            results = []
            train_data_raw = bc_train.value
            val_data_raw = bc_val.value
            thresholds = bc_thresholds.value

            for idx, model in partition:
                original_instance = train_data_raw[idx]
                # Cognitive Reasoning Logic
                diff_features = original_instance[:-1] - val_data_raw[:, :-1]
                y_pred = original_instance[-1] - model.predict(diff_features)
                
                # Evaluate against soft boundaries
                abs_error = np.abs(y_pred - val_data_raw[:, -1])
                binary_vector = np.zeros(len(abs_error))
                binary_vector[abs_error <= thresholds] = 1
                results.append((idx, binary_vector))
            return results

        return expert_rdd.mapPartitions(_reasoning_worker)

    def _bidirectional_voting(self, matrix_rdd, bc_train):
        """
        Phase 4: Filters noise via Forward and Backward Voting.
        """
        matrix_rdd.cache()
        total_experts = matrix_rdd.count()

        # 1. Forward Voting (Column-wise): Identify reliable validation benchmarks
        column_sums = matrix_rdd.mapPartitions(lambda iter: [vec for _, vec in iter]) \
                                .reduce(lambda x, y: x + y)
        
        reliable_mask = np.zeros(len(column_sums), dtype=bool)
        reliable_mask[column_sums > (total_experts / 2)] = True
        bc_reliable_mask = self.sc.broadcast(reliable_mask)

        # 2. Backward Voting (Row-wise): Select high-quality experts
        def _select_worker(partition):
            selected_experts = []
            train_data_raw = bc_train.value
            for idx, binary_vector in partition:
                # Only count votes on reliable benchmarks
                valid_votes = binary_vector[bc_reliable_mask.value]
                if len(valid_votes) > 0 and np.sum(valid_votes) > (len(valid_votes) / 2):
                    selected_experts.append(train_data_raw[idx])
            return selected_experts

        selected_instances = matrix_rdd.mapPartitions(_select_worker)
        # print(f'Debug: Selected Instances Partition Count: {selected_instances.getNumPartitions()}')
        return selected_instances

    def _run_single_pass(self, train_rdd, val_rdd):
        """Executes one full pass of the algorithm (Train -> Validate -> Select)."""
        # Step 1: Calculate Boundaries
        bc_thresholds = self._calculate_soft_boundaries(val_rdd)
        
        # Step 2: Construct Experts
        expert_rdd, bc_train = self._construct_expert_experts(train_rdd)
        
        # Step 3: Reasoning
        matrix_rdd = self._reasoning_and_evaluation(expert_rdd, val_rdd, bc_train, bc_thresholds)
        
        # Step 4: Voting
        selected_rdd = self._bidirectional_voting(matrix_rdd, bc_train)
        
        return selected_rdd

    def run(self, rdd1, rdd2, total_instances=None):
        """
        Main entry point: Executes the distributed cross-experimentation.
        
        Args:
            rdd1: The first partition of the dataset.
            rdd2: The second partition of the dataset.
            total_instances: Optional, for calculating reduction rate.
        
        Returns:
            subset: The final list of selected instances (numpy arrays).
            reduce_rate: The calculated reduction rate.
        """
        # Cross-validation iteration 1
        subset1 = self._run_single_pass(rdd1, rdd2)
        # Cross-validation iteration 2
        subset2 = self._run_single_pass(rdd2, rdd1)

        final_subset = subset1.union(subset2).collect()
        
        reduce_rate = 0.0
        if total_instances:
            reduce_rate = (total_instances - len(final_subset)) / total_instances
            print(f"Original Size: {total_instances}, Selected: {len(final_subset)}")
            print(f"Reduction Rate: {reduce_rate:.4f}, Retention Rate: {1 - reduce_rate:.4f}")
            
        return final_subset, reduce_rate

    @staticmethod
    def preprocess_data(spark, file_dir, partitions_num):
        """
        Static method to load and partition data uniformly.
        """
        df = spark.read.csv(file_dir, header=True)
        for column_name in df.columns:
            df = df.withColumn(column_name, col(column_name).cast("double"))
        
        # Coalesce to 1 to ensure clean conversion, then split
        data_rdd = df.rdd.mapPartitions(lambda iter: [np.array(data) for data in iter]).coalesce(1)
        total_instances = data_rdd.count()
        
        rdd1, rdd2 = data_rdd.randomSplit([0.5, 0.5], seed=42)
        
        # Helper for uniform partitioning
        def _get_balanced_rdd(rdd, total_count, num_parts):
            gap = total_count / num_parts
            def _partition_func(key):
                return int(key / gap)
            
            return rdd.zipWithIndex() \
                      .mapPartitions(lambda iter: [(index, np.array(data)) for data, index in iter]) \
                      .partitionBy(num_parts, _partition_func)

        count1 = rdd1.count()
        print(f"Subset 1 Count: {count1}")
        rdd1_indexed = _get_balanced_rdd(rdd1, count1, partitions_num)
        rdd1_indexed.cache()

        count2 = rdd2.count()
        print(f"Subset 2 Count: {count2}")
        rdd2_indexed = _get_balanced_rdd(rdd2, count2, partitions_num)
        rdd2_indexed.cache()
        
        return rdd1_indexed, rdd2_indexed, total_instances


# ==========================================
# Main Execution Block
# ==========================================
if __name__ == '__main__':
    # Configuration
    parallelism = 16 
    partitions_num = parallelism * 2 
    
    # Spark Setup
    conf = SparkConf().set("spark.default.parallelism", str(parallelism)) \
                      .set("spark.executor.instances", "4") \
                      .set("spark.executor.cores", "4") \
                      .set("spark.executor.memory", "10g") \
                      .set("spark.driver.memory", "3g") \
                      .set("spark.shuffle.memoryFraction", "0.4")
    
    spark = SparkSession.builder \
        .appName("CRDISA_Instance_Selection") \
        .master("yarn") \
        .config(conf=conf).getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel("WARN")

    # Dataset Setup
    data_name = "diabetes"
    # Replace with your actual path
    file_dir = f"./datasets/{data_name}.csv" 
    save_results = False

    # ---------------------------------------------------------
    # Using the Class Structure
    # ---------------------------------------------------------
    
    # 1. Preprocessing (Static Method)
    print("Starting Preprocessing...")
    rdd1, rdd2, total_num = CRDISA.preprocess_data(spark, file_dir, partitions_num)

    # 2. Algorithm Execution (Instance Method)
    print("Initializing CRDISA Algorithm...")
    # You can easily tune parameters here
    crdisa_algo = CRDISA(sc, k_model=9, k_threshold=9, alpha=2.5)
    
    print("Running Selection...")
    subset, reduce_rate = crdisa_algo.run(rdd1, rdd2, total_num)

    # 3. Save Results
    if save_results:
        output_dir = f"./results/{data_name}_selection"
        print(f"Saving results to {output_dir}")
        sc.parallelize(subset).saveAsTextFile(output_dir)

    sc.stop()
    spark.stop()