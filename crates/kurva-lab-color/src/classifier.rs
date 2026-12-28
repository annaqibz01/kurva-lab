//! Image type & palette mode decision-tree classifiers matching `classifier.cpp`.

/// Exact decision tree for image type/quality classification (`0x36c95d2c0`).
pub fn classify_image_type_with_ext(f: &[f64; 20], ext: &str) -> &'static str {
    let is_ext_match = matches!(ext, ".bmp" | ".png" | ".jpeg" | ".tiff");
    if f[18] >= 0.0134977 {
        if f[5] >= 0.867741 {
            if f[2] >= 0.0124402 {
                if f[0] < 0.241446 {
                    if f[3] >= 0.183605 {
                        if f[7] >= 0.00268996 {
                            if f[15] < 1.19829 {
                                "logo_aa 1"
                            } else {
                                "photo 1"
                            }
                        } else {
                            "photo 1"
                        }
                    } else if f[2] >= 0.0225216 {
                        if f[2] >= 0.103327 {
                            "logo_aa 1"
                        } else {
                            "photo 1"
                        }
                    } else if f[5] >= 0.915114 {
                        if f[4] < 0.649337 {
                            "logo_aa 2"
                        } else if (f[13] as f32) < 80543.5 {
                            "photo 1"
                        } else {
                            "logo_aa 2"
                        }
                    } else {
                        "photo 1"
                    }
                } else if f[3] < 0.132534 {
                    "photo 1"
                } else {
                    "logo_aa 2"
                }
            } else if f[4] >= 0.984352 {
                "logo 2"
            } else if f[3] >= 0.091711 {
                "logo_aa 2"
            } else if f[7] >= 0.00301763 {
                "photo 1"
            } else {
                "logo_aa 2"
            }
        } else if f[18] < 0.0649332 {
            if f[15] >= 0.0323685 {
                if (f[10] as f32) < 9497.5 {
                    "photo 1"
                } else {
                    "logo_aa 1"
                }
            } else {
                "logo_aa 2"
            }
        } else {
            if f[0] >= 0.20806 {
                return if f[0] >= 0.928628 {
                    "logo_aa 0"
                } else {
                    "photo 1"
                };
            }
            if f[15] >= 0.158062 || f[4] >= 0.619184 || f[7] >= 0.00190362 {
                return "photo 1";
            }
            if f[1] >= 2.355e-05 {
                "photo 1"
            } else {
                "logo_aa 2"
            }
        }
    } else if f[4] >= 0.960049 {
        if f[18] >= 5.16e-07 {
            if f[0] < 0.380912 {
                if f[2] >= 0.00114401 {
                    "logo_aa 1"
                } else {
                    "logo_aa 2"
                }
            } else {
                "logo_aa 1"
            }
        } else if f[2] < 0.00130897 {
            "logo 2"
        } else {
            "logo_aa 2"
        }
    } else if f[2] >= 0.0197072 {
        if f[18] >= 0.00291393 {
            if f[12] < 2.63168 {
                return if f[2] >= 0.0540923 {
                    "logo_aa 1"
                } else {
                    "photo 1"
                };
            }
            if f[2] < 0.0380126 && f[0] < 0.400423 && f[3] < 0.136656 {
                return if f[8] < 0.000193388 {
                    "photo 1"
                } else {
                    "logo_aa 2"
                };
            }
            "logo_aa 1"
        } else if f[2] < 0.0285461 {
            if f[4] < 0.674069 {
                return if f[2] < 0.0238979 {
                    "logo_aa 2"
                } else {
                    "logo_aa 1"
                };
            }
            if f[18] < 0.00132773 && is_ext_match {
                "logo_aa 1"
            } else {
                "logo_aa 2"
            }
        } else {
            "logo_aa 1"
        }
    } else if f[18] >= 0.00219943 {
        if f[0] < 0.406237 && f[2] >= 0.0162755 {
            "photo 1"
        } else {
            "logo_aa 2"
        }
    } else if f[3] < 0.0923396 {
        if f[16] >= 0.111529 && f[11] < 0.00792502 {
            if (f[13] as f32) < 57.5 {
                "logo_aa 0"
            } else {
                "logo_aa 1"
            }
        } else {
            "logo_aa 2"
        }
    } else if f[2] >= 0.0111265 {
        if f[8] >= 0.000665414 {
            "logo_aa 1"
        } else if (f[9] as f32) >= 400368.0 {
            if f[19] >= 3.515e-07 {
                "logo_aa 2"
            } else {
                "logo_aa 1"
            }
        } else {
            "logo_aa 2"
        }
    } else {
        "logo_aa 2"
    }
}

/// Exact decision tree for palette mode classification (`0x36c95da40`).
pub fn classify_palette_mode(f: &[f64; 62]) -> &'static str {
    if f[50] < 2.69034 {
        if f[50] >= 1.73555 {
            if f[51] < 995.704 && f[36] >= 2.5 {
                if f[39] >= 0.351533 {
                    if f[13] >= 0.938407 {
                        "13"
                    } else if f[50] < 2.52056 {
                        "13"
                    } else {
                        "4"
                    }
                } else {
                    "3"
                }
            } else {
                "2"
            }
        } else if f[51] < 217.677 && f[37] < 35.25 {
            "3"
        } else {
            "2"
        }
    } else if f[40] < 0.288933 {
        if f[39] >= 0.333629 {
            if f[15] >= 6.5 {
                return "4";
            }
            if f[12] >= 2.2514 {
                return "13";
            }
            if f[36] >= 3.5 {
                return if f[39] < 0.413465 { "3" } else { "4" };
            }
        }
        "3"
    } else if f[13] >= 2.04511 {
        if f[36] < 7.5 {
            if f[50] < 3.56775 {
                if f[51] >= 3296.27 {
                    return "2";
                }
            } else if f[41] < 0.160751 {
                return "5";
            }
        }
        "13"
    } else if f[15] >= 7.5 {
        if f[36] < 5.5 {
            return if f[41] < 0.136787 { "5" } else { "4" };
        }
        if f[3] >= 8.5 {
            return if f[44] < 0.129347 { "8" } else { "9" };
        }
        if f[16] >= 6.5 {
            return if f[42] < 0.313304 { "6" } else { "7" };
        }
        "13"
    } else {
        if f[51] >= 2004.84 {
            return if f[0] < 986.0 { "2" } else { "3" };
        }
        if f[36] >= 6.5 && f[10] < 1.24186 {
            return "8";
        }
        "13"
    }
}
