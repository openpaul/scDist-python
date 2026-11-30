# Minimal reproductions of issues found in upstream scDist (phillipnicol/scDist@a198d22)
# while porting it to Python.  Run with:  pixi run bugs   (from r-reference/)
suppressPackageStartupMessages({
  library(lmerTest); library(ashr); library(irlba)
})
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "upstream", "scDist.R"))

banner <- function(x) cat("\n==========", x, "==========\n")
try_msg <- function(expr) tryCatch({ force(expr); "no error" }, error = function(e) paste("ERROR:", conditionMessage(e)))

make_data <- function(n_pat = 6, J = 30, G = 40, seed = 1) {
  set.seed(seed)
  ct <- rep(c("A", "B"), each = n_pat * J)
  patient <- rep(rep(paste0("p", 1:n_pat), each = J), 2)
  cond <- rep(rep(c(0, 1), length.out = n_pat), each = J)
  cond <- c(cond, cond)
  Y <- matrix(rnorm(G * length(ct)), nrow = G)
  Y <- Y + outer(rnorm(G), cond)  # condition effect in every gene
  rownames(Y) <- paste0("g", 1:G)
  list(Y = Y, meta = data.frame(cell_type = ct, patient = patient, condition = cond))
}

# ---------------------------------------------------------------------------
banner("1. D.se uses 2*sd^2 instead of 2*sd^4 (pcDiff)")
set.seed(1); d <- 20; beta <- rnorm(d)
for (s in c(0.2, 1, 3)) {
  sd <- rep(s, d)
  Dhat <- replicate(20000, { b <- rnorm(d, beta, s); sum(b^2 - sd^2) })
  cat(sprintf("s=%.1f empirical SD(D.hat)=%7.3f  upstream formula=%7.3f  corrected=%7.3f\n",
              s, sd(Dhat), sqrt(sum(4 * beta^2 * sd^2 + 2 * sd^2)), sqrt(sum(4 * beta^2 * sd^2 + 2 * sd^4))))
}

# ---------------------------------------------------------------------------
banner("2. numeric cluster labels: out$vals[[i]] indexes by position")
dat <- make_data()
meta <- dat$meta
meta$cluster_id <- ifelse(meta$cell_type == "A", 5, 7)  # e.g. Seurat-style integer clusters
out <- suppressWarnings(scDist(dat$Y, meta, fixed.effects = "condition", random.effects = "patient",
                               clusters = "cluster_id", d = 5))
cat("rownames(out$results):", rownames(out$results), "\n")
cat("length(out$vals):", length(out$vals), "  names(out$vals):", deparse(names(out$vals)), "\n")
cat("non-NULL entries at positions:", which(!vapply(out$vals, is.null, TRUE)), "\n")
cat("out$vals[['5']] is NULL:", is.null(out$vals[["5"]]), "\n")
meta$cluster_id <- ifelse(meta$cell_type == "A", 0, 1)  # 0-based labels
cat("with labels 0/1:", try_msg(suppressWarnings(scDist(dat$Y, meta, "condition", "patient", "cluster_id", d = 5))), "\n")
