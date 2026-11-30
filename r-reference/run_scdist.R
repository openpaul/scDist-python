# Reference harness: run the *upstream* scDist R code on a dataset written by
# Python (tests/r_bridge.py) and dump all intermediate quantities to JSON.
#
# usage: Rscript run_scdist.R <input_dir> <output.json>
#
# input_dir contains
#   X.bin        float64, cells x genes in C order (== genes x cells column-major)
#   meta.csv     per-cell metadata (all columns as strings)
#   config.json  {fixed, random, clusters, d, truncate, min_cells, pca, seed,
#                 n_genes, n_cells, numeric: [...], factors: {col: [levels]},
#                 weights: bool, n_post_ref, n_mc_ref}
#   weights.bin  (optional) float64 gene weights
suppressPackageStartupMessages({
  library(lmerTest)
  library(lme4)
  library(ashr)
  library(irlba)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
in_dir <- args[1]
out_file <- args[2]
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "upstream", "scDist.R"))

cfg <- fromJSON(file.path(in_dir, "config.json"), simplifyVector = TRUE)
set.seed(cfg$seed)

G <- cfg$n_genes
N <- cfg$n_cells
X <- matrix(readBin(file.path(in_dir, "X.bin"), "double", n = G * N, endian = "little"),
            nrow = G, ncol = N)
rownames(X) <- paste0("g", seq_len(G))
colnames(X) <- paste0("c", seq_len(N))

meta <- read.csv(file.path(in_dir, "meta.csv"), colClasses = "character", check.names = FALSE)
for (col in cfg$numeric) meta[[col]] <- as.numeric(meta[[col]])
for (col in names(cfg$factors)) meta[[col]] <- factor(meta[[col]], levels = cfg$factors[[col]])

weights <- NULL
if (isTRUE(cfg$weights)) {
  weights <- readBin(file.path(in_dir, "weights.bin"), "double", n = G, endian = "little")
}

if (identical(cfg$pca, "exact")) {
  # Replace irlba by an exact truncated PCA so that downstream steps can be
  # compared to machine precision (irlba is iterative with tol = 1e-5).
  prcomp_irlba <- function(x, n = 3, ...) {
    p <- prcomp(x, center = TRUE, scale. = FALSE, rank. = n)
    p$sdev <- p$sdev[seq_len(n)]
    p
  }
}

random <- if (length(cfg$random) == 0) c() else cfg$random
warns <- character(0)
out <- withCallingHandlers(
  scDist(X, meta,
         fixed.effects = cfg$fixed,
         random.effects = random,
         clusters = cfg$clusters,
         d = cfg$d,
         truncate = isTRUE(cfg$truncate),
         min.count.per.cell = cfg$min_cells,
         weights = weights),
  warning = function(w) {
    warns <<- c(warns, conditionMessage(w))
    invokeRestart("muffleWarning")
  })

res <- out$results
clusters_out <- list()
for (nm in names(out$vals)) {
  v <- out$vals[[nm]]
  if (is.null(v)) next
  d <- length(v$beta)
  # refit the per-PC models to expose variance parameters
  theta <- rep(NA_real_, 0)
  sigma <- rep(NA_real_, d)
  data <- v$data
  for (k in seq_len(d)) {
    data$y <- v$scores[, k]
    if (length(random) > 0) {
      fit <- lmer(out$design, data = data, REML = TRUE,
                  control = lmerControl(check.conv.singular = "ignore"))
      theta <- c(theta, unname(getME(fit, "theta")))
      sigma[k] <- sigma(fit)
    } else {
      fit <- lm(out$design, data = data)
      sigma[k] <- summary(fit)$sigma
    }
  }
  # deterministic ash quantities
  a <- ash(betahat = v$beta, sebetahat = v$beta_sd)
  pp <- comp_postprob(a$fitted_g, a$data)
  # high-precision references for the stochastic outputs
  post <- get_post_sample(a, cfg$n_post_ref)
  Dp <- apply(post, 1, function(b) sqrt(sum(b^2)))
  mysum <- rep(0, cfg$n_mc_ref)
  for (k in seq_len(d)) mysum <- mysum + rf(cfg$n_mc_ref, df1 = 1, df2 = v$dfs[k])
  clusters_out[[nm]] <- list(
    beta = v$beta, beta_sd = v$beta_sd, dfs = v$dfs,
    D_hat = v$D.hat, D_se = v$D.se, W = v$W,
    p_sum = v$p.sum, p_max = v$p.max,
    D_post_med = unname(v$D.post.med), D_post_lb = unname(v$D.post.lb),
    D_post_ub = unname(v$D.post.ub),
    lambda = v$lambda,
    loadings = unname(v$loadings),
    beta_hat = unname(drop(v$beta.hat)),
    theta = if (length(random) > 0) matrix(theta, ncol = length(random), byrow = TRUE) else NULL,
    sigma = sigma,
    ash_pi = a$fitted_g$pi, ash_a = a$fitted_g$a, ash_b = a$fitted_g$b,
    ash_postprob = unname(pp),
    ref_D_med = unname(median(Dp)),
    ref_D_lb = unname(quantile(Dp, 0.025)),
    ref_D_ub = unname(quantile(Dp, 0.975)),
    ref_p_sum = (sum(mysum > v$W) + 1) / (cfg$n_mc_ref + 1)
  )
}

json <- list(
  results = list(cluster = rownames(res), dist = res[["Dist."]],
                 ci_low = res[["95% CI (low)"]], ci_high = res[["95% CI (upper)"]],
                 pval = res[["p.val"]]),
  vals_names = names(out$vals),
  clusters = clusters_out,
  design = deparse(out$design),
  warnings = warns,
  versions = list(R = R.version.string,
                  lme4 = as.character(packageVersion("lme4")),
                  lmerTest = as.character(packageVersion("lmerTest")),
                  ashr = as.character(packageVersion("ashr")),
                  mixsqp = as.character(packageVersion("mixsqp")),
                  irlba = as.character(packageVersion("irlba")))
)
writeLines(toJSON(json, digits = I(17), auto_unbox = TRUE, null = "null", na = "null",
                  matrix = "rowmajor"), out_file)
