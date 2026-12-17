data_root <- normalizePath(Sys.getenv('HOCA_DATA'), mustWork=FALSE)
output_root <- normalizePath(Sys.getenv('HOCA_OUTPUT'), mustWork=FALSE)
input_file <- function(path) {
  if (!is.character(path) || length(path) != 1L) return(path)
  path <- gsub('${HOCA_DATA}', data_root, path, fixed=TRUE)
  path <- gsub('${HOCA_OUTPUT}', output_root, path, fixed=TRUE)
  data_prefix <- paste0(data_root, .Platform$file.sep)
  output_prefix <- paste0(output_root, .Platform$file.sep)
  if (startsWith(path, output_prefix) && !base::file.exists(path)) {
    alternative <- file.path(data_root, substring(path, nchar(output_prefix)+1L))
    if (base::file.exists(alternative)) return(alternative)
  }
  if (startsWith(path, data_prefix)) {
    alternative <- file.path(output_root, substring(path, nchar(data_prefix)+1L))
    if (base::file.exists(alternative)) return(alternative)
  }
  path
}
output_file <- function(path) {
  data_prefix <- paste0(data_root, .Platform$file.sep)
  if (startsWith(path, data_prefix)) path <- file.path(output_root, substring(path, nchar(data_prefix)+1L))
  if (path != output_root && !startsWith(path, paste0(output_root, .Platform$file.sep))) stop('Write location must be inside HOCA_OUTPUT.')
  base::dir.create(dirname(path), recursive=TRUE, showWarnings=FALSE)
  path
}
fread <- function(input=NULL, cmd=NULL, ...) {
  if (!is.null(cmd)) {
    stopifnot(startsWith(cmd, 'gzip -dc '))
    path <- gsub("^['\"]|['\"]$", '', substring(cmd, 10L))
    return(data.table::fread(cmd=paste('gzip -dc', shQuote(input_file(path))), ...))
  }
  data.table::fread(input_file(input), ...)
}
fwrite <- function(x, file, ...) data.table::fwrite(x, output_file(file), ...)
readRDS <- function(file, ...) base::readRDS(input_file(file), ...)
saveRDS <- function(object, file, ...) base::saveRDS(object, output_file(file), ...)
read.csv <- function(file, ...) utils::read.csv(input_file(file), ...)
read.delim <- function(file, ...) utils::read.delim(input_file(file), ...)
read.table <- function(file, ...) utils::read.table(input_file(file), ...)
write.csv <- function(x, file, ...) utils::write.csv(x, output_file(file), ...)
write.table <- function(x, file, ...) utils::write.table(x, output_file(file), ...)
readLines <- function(con, ...) base::readLines(input_file(con), ...)
writeLines <- function(text, con, ...) base::writeLines(text, output_file(con), ...)
file.exists <- function(...) vapply(c(...), function(path) base::file.exists(input_file(path)), logical(1L), USE.NAMES=FALSE)
source <- function(file, ...) base::source(input_file(file), ...)
dir.create <- function(path, ...) base::dir.create(output_file(path), ...)
