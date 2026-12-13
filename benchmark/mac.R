# Run from the repository root with Rscript --vanilla benchmark/mac.R
# Requires Git, an R C++ toolchain, Rcpp and RcppArmadillo.
# Each process loads only one revision of the header-only solver.
refs <- c(base = "3ff46ef1e9e005a35e96704ac3650fdf379c31d6",
          candidate = "ee044c5449d9924fdd73c715cd4779df2a24ce2f")

measure <- function(g, p, batch) {
  set.seed(seed = 41L)
  mu <- rnorm(n = g)
  clusters <- replicate(n = 48L, expr = {
    k <- min(g, p)
    list(g_idx = sort(x = sample.int(n = g, size = k)),
         mu_cluster = rnorm(n = p),
         Psi = matrix(data = rnorm(n = p * k), nrow = p))
  }, simplify = FALSE)
  expected <- c(mu, unlist(x = lapply(X = clusters, FUN = function(cl)
    drop(x = cl$mu_cluster + cl$Psi %*% mu[cl$g_idx]))))
  ptr <- get_poly_optimizer(data = clusters, mu_global = mu, max_threads = 1L)
  start <- numeric(length = length(x = expected))
  fit <- function() optim_poly(val = start, ptr = ptr, rel_eps = 1e-8,
                               max_it = 1000L, n_threads = 1L, c1 = 1e-4, c2 = .9)
  ref <- fit()
  error <- max(abs(x = ref$par - expected))
  if (!ref$convergence || !is.finite(x = error) || error > 1e-6)
    stop(sprintf("Fit failed at (%d,%d), max parameter error %.3g", g, p, error))
  ms <- replicate(n = 3L, expr = {
    elapsed <- system.time(gcFirst = FALSE, expr = {
      for (j in seq_len(length.out = batch)) result <- fit()
    })[["elapsed"]]
    stopifnot(identical(x = result, y = ref))
    1000 * elapsed / batch
  })
  list(ms = ms, fit = ref, error = error)
}

shapes <- data.frame(n1 = c(4, 32, 3, 4, 5, 16, 4, 16, 32),
                     n2 = c(1,  1, 3, 4, 5,  4,16, 16, 32),
                     batch = c(150, 12, 75, 60, 40, 12, 12, 2, 1))
args <- commandArgs(trailingOnly = TRUE)
if (length(x = args)) {
  src <- args[[1L]]
  Rcpp::sourceCpp(file = file.path(src, "poly-ex.cpp"), cacheDir = src)
  results <- lapply(X = seq_len(length.out = nrow(x = shapes)), FUN = function(i)
    measure(g = shapes$n1[i], p = shapes$n2[i], batch = shapes$batch[i]))
  saveRDS(object = results, file = args[[2L]])
  quit(save = "no")
}

for (pkg in c("Rcpp", "RcppArmadillo"))
  if (!requireNamespace(package = pkg, quietly = TRUE))
    stop("Install Rcpp and RcppArmadillo before running this benchmark.")
Sys.setenv(OMP_NUM_THREADS = "1", OMP_DYNAMIC = "FALSE", OPENBLAS_NUM_THREADS = "1",
           VECLIB_MAXIMUM_THREADS = "1", MKL_NUM_THREADS = "1")
print(x = refs)
print(x = sessionInfo())
for (build in names(x = refs)) {
  folder <- file.path(tempdir(), build)
  dir.create(path = folder)
  archive <- file.path(folder, "src.tar")
  status <- system2(command = "git", args = c("archive", "-o", shQuote(string = archive),
                                            refs[[build]], "inst/include", "inst/poly-ex.cpp"))
  if (status != 0L) stop("Run in a full clone of boennecd/psqn.")
  untar(tarfile = archive, exdir = folder)
  code <- readLines(con = file.path(folder, "inst", "poly-ex.cpp"))
  remove <- grepl(pattern = "Rcpp::(plugins[(]openmp|depends[(]psqn)", x = code)
  stopifnot(sum(remove) == 2L)
  writeLines(text = code[!remove], con = file.path(folder, "inst", "include", "poly-ex.cpp"))
}

order <- c("base", "candidate", "candidate", "base")
runs <- lapply(X = seq_along(along.with = order), FUN = function(i) {
  message("Run ", i, "/4, ", order[i])
  src <- file.path(tempdir(), order[i], "inst", "include")
  output <- tempfile()
  status <- system2(command = file.path(R.home(component = "bin"), "Rscript"),
                    args = c("--vanilla", "benchmark/mac.R", shQuote(string = c(src, output))))
  if (status != 0L) stop("Benchmark subprocess failed.")
  readRDS(file = output)
})
summary_table <- shapes[c("n1", "n2")]
for (i in seq_len(length.out = nrow(x = shapes))) {
  row <- lapply(X = runs, FUN = function(run) run[[i]])
  stopifnot(identical(x = row[[1]]$fit, y = row[[4]]$fit),
            identical(x = row[[2]]$fit, y = row[[3]]$fit))
  summary_table$base_ms[i] <- median(x = c(row[[1]]$ms, row[[4]]$ms))
  summary_table$candidate_ms[i] <- median(x = c(row[[2]]$ms, row[[3]]$ms))
  summary_table$identical_fit[i] <- identical(x = row[[1]]$fit, y = row[[2]]$fit)
  summary_table$max_delta[i] <- max(abs(x = row[[1]]$fit$par - row[[2]]$fit$par))
}
summary_table$speedup <- summary_table$base_ms / summary_table$candidate_ms
print(x = summary_table, digits = 4, row.names = FALSE)
message("Speedup above 1 means faster. All fits converged within 1e-6 of the analytic solution.")
output <- tempfile(pattern = "psqn-mac-", tmpdir = file.path(getwd(), "benchmark"), fileext = ".rds")
saveRDS(object = list(summary = summary_table, shapes = shapes, builds = order,
                      runs = runs, revisions = refs, session = sessionInfo()), file = output)
message("Saved ", output)
