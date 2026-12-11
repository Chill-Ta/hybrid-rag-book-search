import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Hybrid Information Retrieval Engine",
  description:
    "Comparing Sparse Lexical Matching (Sublinear TF-IDF), Dense Semantic Search (BERT 384d), and Reciprocal Rank Fusion",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col font-sans">{children}</body>
    </html>
  );
}
