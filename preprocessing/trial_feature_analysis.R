library(tidyverse)
library(jsonlite)
library(janitor)

## Load data (ensure working directory is data root)
data_dirs <- c(
  "OldPointingData",
  "NewPointingData"#,
  # "NonPointingData"
)


annotations <- map_df(data_dirs, function(dir) {
  
  annotation_path <- file.path(dir, "Annotations.json")
  
  if (!file.exists(annotation_path)) {
    warning("No annotation file found in ", dir)
    return(NULL)
  }
  json_text <- readLines(annotation_path)
  json_text <- gsub("\\bNaN\\b", "null", json_text)
  ann <- jsonlite::fromJSON(json_text)
  
  
  ann <- purrr::imap_dfr(ann, function(trial, filename) {
    tibble(filename = filename, !!!trial)
  })
  
  ann <- ann %>%
    unnest_wider(Behaviour, names_sep = ".")
  
  # ann %>%
  #   bind_rows(.id = "filename") %>%
  #   mutate(source_dir = dir)
  return(ann)
})


all_files <- map(data_dirs, ~ list.files(file.path(.x, "AUGMENTED"), full.names = TRUE, pattern = "*.csv")) %>%
  unlist()

# This is real slow
data <- map_df(all_files, function(path) {
  
  df <- read_csv(path) %>% clean_names()
  file_only <- basename(path)
  
  df %>%
    mutate(filename = file_only)
})

merged_data <- left_join(data, annotations, by = "filename")


aligned <- merged_data %>%
  mutate(
    aligned_time = Frame - First.Gesture.Frame
  )


## Plot the given feature for all trials
plot_feature <- function(df, feature){
  ggplot(df, aes(time, .data[[feature]], group = trial, color = condition)) +
  geom_line(alpha = 0.25) +
  stat_summary(aes(group = condition), fun = mean, geom = "line",
               color = "black", size = 1.1) +
  stat_summary(aes(group = condition), fun.data = mean_sdl,
               geom = "ribbon", alpha = 0.15, fill = "grey") +
  facet_wrap(~ condition) +
  labs(title = paste(feature, "over Time")) +
  theme_minimal()
}

plot_feature(data, "joint_velocity")
plot_feature(data, "joint_distance")



# Refined Plots
data %>%
  filter(condition == "conditionA") %>%
  ggplot(aes(time, joint_angle, color = trial)) +
  geom_line(alpha = 0.8) +
  labs(title = "Participant P01 – Condition A Variability",
       x = "Time", y = "Joint Angle")










