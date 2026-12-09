# Run in a fresh R process for each build. Set R_LIBS to that installation
# and OMP_DYNAMIC=FALSE for a fixed OpenMP team size. Set
# OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 1.
# Rscript --vanilla benchmark/polynomial.R 10 50 1 7 results.rds
# Arguments: global dimension, clusters, optimizer threads, repeats, output.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(x = args) == 5L)
n_global <- as.integer(x = args[[1L]])
n_clusters <- as.integer(x = args[[2L]])
threads <- as.integer(x = args[[3L]])
repeats <- as.integer(x = args[[4L]])
stopifnot(n_global > 0L, n_clusters > 0L, threads > 0L, repeats > 0L)

Rcpp::sourceCpp(file = system.file("poly-ex.cpp", package = "psqn"),
                rebuild = TRUE)
set.seed(seed = 1L)
mu_global <- rnorm(n = n_global)
clusters <- replicate(n = n_clusters, expr = {
  n <- sample.int(n = n_global, size = 1L)
  list(g_idx = sort(x = sample.int(n = n_global, size = n)),
       mu_cluster = rnorm(n = n),
       Psi = matrix(data = rnorm(n = n * n), nrow = n, ncol = n))
}, simplify = FALSE)
private <- lapply(X = clusters, FUN = function(cl)
  drop(x = cl$mu_cluster + cl$Psi %*% mu_global[cl$g_idx]))
solution <- c(mu_global, unlist(x = private))
start <- numeric(length = length(x = solution))
ptr <- get_poly_optimizer(data = clusters, mu_global = mu_global,
                          max_threads = threads)
fit <- function() optim_poly(val = start, ptr = ptr, rel_eps = 1e-8,
                             max_it = 1000L, n_threads = threads,
                             c1 = 1e-4, c2 = .9)
reference <- fit()
stopifnot(reference$convergence,
          max(abs(x = reference$par - solution)) < 1e-6)
elapsed <- replicate(n = repeats, expr = {
  time <- system.time(expr = result <- fit(), gcFirst = FALSE)[["elapsed"]]
  stopifnot(identical(x = reference, y = result))
  time
})
saveRDS(object = list(elapsed = elapsed, fit = reference), file = args[[5L]])
print(x = c(median_seconds = median(x = elapsed), value = reference$value,
            reference$counts))
