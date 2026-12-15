# From the package root, run Rscript R/prepare_real.R boston or gse32448.
# Rebuild the design independently and compare its training rows with the
# frozen inputs. The saved splits and injected controls are part of the design.

standardize <- function(x, rows) {
  means <- colMeans(x[rows, , drop = FALSE])
  centered <- sweep(x, 2L, means, "-")
  # The original preprocessing used the population standard deviation.
  scale <- sqrt(colMeans(centered[rows, , drop = FALSE]^2))
  scale[scale < 1e-8] <- 1
  sweep(centered, 2L, scale, "/")
}

split_rows <- function(plan, name) {
  rows <- which(plan$split == name)
  stopifnot(length(rows) > 0, identical(sort(plan$order[rows]), seq_along(rows)))
  rows[order(plan$order[rows])]
}

boston_design <- function(plan, train) {
  if (!requireNamespace("MASS", quietly = TRUE)) stop("Install the R package MASS.")
  observations <- MASS::Boston
  stopifnot(nrow(observations) == nrow(plan), ncol(observations) == 14L)
  # The frozen scaler used round(0.60 * 506) = 304 rows, while the model
  # fit used floor(0.60 * 506) = 303. The first validation row was therefore
  # included in the scaling means and SDs for both predictors and medv.
  scale_rows <- c(train, split_rows(plan, "val")[1L])
  stopifnot(length(train) == 303L, length(scale_rows) == 304L)
  z <- standardize(as.matrix(observations), scale_rows)
  list(y = z[, "medv"], X = z[, colnames(z) != "medv", drop = FALSE])
}

gse_design <- function(plan, train) {
  if (!requireNamespace("GEOquery", quietly = TRUE) ||
      !requireNamespace("Biobase", quietly = TRUE)) {
    stop("Install GEOquery and Biobase with BiocManager::install().")
  }
  geo_args <- list(GEO = "GSE32448", GSEMatrix = TRUE, getGPL = FALSE, AnnotGPL = FALSE)
  if ("returnType" %in% names(formals(GEOquery::getGEO))) {
    geo_args$returnType <- "ExpressionSet"
  }
  series <- do.call(GEOquery::getGEO, geo_args)
  chosen <- which(vapply(series, function(x) Biobase::annotation(x) == "GPL570", logical(1)))
  if (length(chosen) != 1L) stop("Expected one GSE32448 GPL570 expression matrix.")
  eset <- series[[chosen]]
  x <- t(Biobase::exprs(eset))
  phenotype <- Biobase::pData(eset)
  ids <- plan$sample_id
  stopifnot(!anyDuplicated(ids), setequal(ids, rownames(x)),
            setequal(ids, rownames(phenotype)))
  x <- x[ids, , drop = FALSE]
  titles <- as.character(phenotype[ids, "title"])
  # Each tumor/normal pair shares a grade code and patient number.
  pattern <- "^.*[_ -](T|N|B)[_ -](WD|PD)[_ -]([0-9]+) *$"
  stopifnot(all(grepl(pattern, titles)))
  y <- as.numeric(sub(pattern, "\\1", titles) == "T")
  patient <- sub(pattern, "\\2_\\3", titles)
  groups <- split(plan$split, patient)
  stopifnot(length(groups) == 40L, all(lengths(groups) == 2L),
            all(vapply(groups, function(g) length(unique(g)) == 1L, logical(1))))

  for (j in which(colSums(is.na(x)) > 0)) {
    x[is.na(x[, j]), j] <- median(x[, j], na.rm = TRUE)
  }
  if (median(x) > 20) x <- log2(pmax(x, 0) + 1)
  # A common variance denominator preserves the ordering of probes.
  variances <- apply(x[train, , drop = FALSE], 2L, var)
  top <- order(-variances, seq_along(variances))[1:40]
  list(y = y, X = standardize(x[, top, drop = FALSE], train))
}

prepare_real <- function(setting) {
  if (!setting %in% c("boston", "gse32448")) stop("Choose boston or gse32448.")
  source_dir <- file.path("data", "real", setting, "seed_400")
  plan <- read.csv(file.path(source_dir, "preparation.csv"), stringsAsFactors = FALSE)
  stopifnot(identical(plan$observation, seq_len(nrow(plan))),
            setequal(plan$split, c("train", "val", "test")))
  train <- split_rows(plan, "train")
  data <- switch(setting, boston = boston_design(plan, train),
                 gse32448 = gse_design(plan, train))

  # These fixed AR(1) controls (rho = 0.25) were generated with NumPy's
  # default_rng(400 + 8801) and stored after training-set standardization.
  control_names <- paste0("negative_control_", seq_len(if (setting == "boston") 12L else 30L))
  full <- cbind(y = data$y, data$X, as.matrix(plan[, control_names, drop = FALSE]))
  frozen <- read.csv(file.path(source_dir, "train.csv"), check.names = FALSE)
  fitted <- full[train, , drop = FALSE]
  colnames(fitted) <- names(frozen)
  stopifnot(all(is.finite(full)), identical(dim(fitted), dim(frozen)))
  # The archived arrays are float32. R uses double precision.
  difference <- max(abs(fitted - as.matrix(frozen)))
  if (difference > 2e-6) stop("Training design mismatch. Maximum difference = ", difference)

  destination <- file.path("work", "real", setting)
  dir.create(destination, recursive = TRUE, showWarnings = FALSE)
  write.csv(cbind(plan[c("observation", "split", "order")], full),
            file.path(destination, "prepared.csv"), row.names = FALSE)
  write.csv(fitted, file.path(destination, "train.csv"), row.names = FALSE)
  message("Verified the training rows. Maximum absolute difference = ", difference)
  message("Saved the reconstructed design in ", destination)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 1L) stop("Usage: Rscript R/prepare_real.R boston|gse32448")
  prepare_real(args[[1]])
}
